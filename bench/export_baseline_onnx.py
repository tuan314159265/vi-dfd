"""Export E1 CRNN or VietOCR baseline checkpoints to batch-1 FP32 ONNX (opset 17)."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class CRNNOnnxWrapper(nn.Module):
    """Single-pass CRNN-CTC logits wrapper for batch-1 ONNX export."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)


class VietOCROnnxWrapper(nn.Module):
    """Fixed-horizon (26-step) greedy AR wrapper matching VietOCRAdapter.predict."""

    def __init__(self, adapter, max_steps: int = 26):
        super().__init__()
        self.model = adapter.model
        self.go_id = int(adapter.vocab.go)
        self.eos_id = int(adapter.vocab.eos)
        self.max_steps = int(max_steps)

    def forward(self, images):
        # Inline Vgg.forward using non-negative permute/transpose axes so ONNX Transpose
        # does not inherit upstream VietOCR's invalid perm=[-1, 0, 1] attribute.
        vgg = self.model.cnn.model
        conv = vgg.last_conv_1x1(vgg.features((images + 1.0) / 2.0))
        src = conv.transpose(2, 3).flatten(2).permute(2, 0, 1)
        encoder_outputs, hidden = self.model.transformer.encoder(src)
        decoder = self.model.transformer.decoder
        batch_size = images.shape[0]
        token = torch.full((batch_size,), self.go_id, dtype=torch.long, device=images.device)
        ended = torch.zeros((batch_size,), dtype=torch.bool, device=images.device)
        eos = torch.full_like(token, self.eos_id)
        outputs = []
        enc_batched = encoder_outputs.permute(1, 0, 2)
        for _ in range(self.max_steps):
            embedded = decoder.embedding(token.unsqueeze(0))
            attn = decoder.attention(hidden, encoder_outputs).unsqueeze(1)
            weighted = torch.bmm(attn, enc_batched).permute(1, 0, 2)
            rnn_input = torch.cat((embedded, weighted), dim=2)
            out, next_hidden = decoder.rnn(rnn_input, hidden.unsqueeze(0))
            hidden = next_hidden.squeeze(0)
            # Keep 3D (1, B, D) so Linear exports as MatMul+Add instead of shared Gemm(transB=1),
            # which otherwise fails onnxruntime.quantization.quantize_dynamic on repeated steps.
            logits_3d = decoder.fc_out(torch.cat((out, weighted, embedded), dim=2))
            outputs.append(logits_3d.transpose(0, 1))
            next_token = logits_3d.squeeze(0).argmax(dim=-1)
            next_token = torch.where(ended, eos, next_token)
            ended = ended | (next_token == self.eos_id)
            token = next_token
        return torch.cat(outputs, dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify-data', type=Path, required=True, help='validation LMDB directory')
    p.add_argument('--verify-samples', type=int, default=32)
    p.add_argument('--atol', type=float, default=2e-3)
    p.add_argument('--rtol', type=float, default=2e-3)
    args = p.parse_args()

    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image
    from bench.predict_baseline_onnx import decode_baseline_logits
    from dfd.baselines import build_baseline
    from dfd.evaluation import read_lmdb
    from dfd.teacher_data import image_transform

    torch.set_num_threads(4)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = ckpt['config']
    variant = config['variant']
    model = build_baseline(config, pretrained=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()

    if variant == 'crnn':
        wrapper = CRNNOnnxWrapper(model).eval()
        meta_extra = {
            'variant': 'crnn',
            'decode_type': 'ctc',
            'characters': list(model.characters),
            'horizon': 'single-pass CNN-BiLSTM-CTC (64 time steps)',
        }
    elif variant == 'vietocr':
        wrapper = VietOCROnnxWrapper(model, max_steps=26).eval()
        meta_extra = {
            'variant': 'vietocr',
            'decode_type': 'vietocr_ar',
            'vocab_i2c': {str(k): v for k, v in model.vocab.i2c.items()},
            'go_id': int(model.vocab.go),
            'eos_id': int(model.vocab.eos),
            'max_steps': 26,
            'horizon': 'fixed maximum (26 AR steps); no early termination',
        }
    else:
        raise ValueError(f'Unsupported baseline variant for ONNX export: {variant}')

    samples = read_lmdb(args.verify_data)[:args.verify_samples]
    if not samples:
        raise ValueError('Verification samples required')
    transform = image_transform(False)

    def tensor(sample):
        return transform(Image.open(io.BytesIO(sample.image)).convert('RGB')).unsqueeze(0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            tensor(samples[0]),
            str(args.output),
            opset_version=17,
            input_names=['images'],
            output_names=['logits'],
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(args.output))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(args.output), sess_options=options, providers=['CPUExecutionProvider'])

    maximum_error = 0.0
    with torch.inference_mode():
        for sample in samples:
            x = tensor(sample)
            original = model.predict(x)[0]
            expected = wrapper(x).numpy()
            actual = session.run(None, {'images': x.numpy()})[0]
            np.testing.assert_allclose(actual, expected, atol=args.atol, rtol=args.rtol)
            decoded = decode_baseline_logits(actual[0], meta_extra)
            if decoded != original:
                raise ValueError(f'Decoded mismatch: {decoded!r} vs {original!r}; export is not equivalent')
            maximum_error = max(maximum_error, float(np.max(np.abs(actual - expected))))

    record = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': digest(args.checkpoint),
        'onnx_sha256': digest(args.output),
        'opset_version': 17,
        'torch_version': torch.__version__,
        'onnxruntime_version': ort.__version__,
        'batch_size': 1,
        'input_shape': [1, 3, 32, 128],
        'verified_samples': len(samples),
        'max_abs_error': maximum_error,
        'precision': 'fp32',
        **meta_extra,
    }
    args.output.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
