import numpy as np
import pytest

from bench.predict_baseline_onnx import decode_baseline_logits, decode_ctc_ids, decode_vietocr_ids


def test_ctc_decode_collapses_repeats_and_blanks():
    chars = ['a', 'ấ', 'đ']
    assert decode_ctc_ids([0, 1, 1, 0, 2, 3, 3, 0], chars) == 'aấđ'
    assert decode_ctc_ids([0, 0, 0], chars) == ''
    assert decode_ctc_ids([2, 0, 2], chars) == 'ấấ'


def test_vietocr_decode_stops_at_eos_and_marks_reserved():
    vocab = {'0': '<pad>', '1': '<sos>', '2': '<eos>', '3': '<unk>', '4': 'ấ', '5': 'đ'}
    assert decode_vietocr_ids([4, 5, 2, 4], vocab, eos_id=2) == 'ấđ'
    assert decode_vietocr_ids([2, 4], vocab, eos_id=2) == ''
    assert decode_vietocr_ids([4, 3, 5, 2], vocab, eos_id=2) == 'ấ\ufffdđ'


def test_decode_baseline_logits_dispatches():
    logits = np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float32)
    assert decode_baseline_logits(logits, {'decode_type': 'ctc', 'characters': ['a', 'ệ']}) == 'aệ'
    with pytest.raises(ValueError):
        decode_baseline_logits(logits, {'decode_type': 'unknown'})


def test_crnn_onnx_export_roundtrip_matches_pytorch(tmp_path):
    torch = pytest.importorskip('torch')
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from bench.export_baseline_onnx import CRNNOnnxWrapper
    from dfd.baselines import CRNN

    torch.manual_seed(0)
    model = CRNN('aấđ').eval()
    wrapper = CRNNOnnxWrapper(model).eval()
    x = torch.randn(1, 3, 32, 128)
    out_path = tmp_path / 'crnn_test.onnx'
    with torch.inference_mode():
        torch.onnx.export(wrapper, x, str(out_path), opset_version=17,
                          input_names=['images'], output_names=['logits'], do_constant_folding=True)
        expected = wrapper(x).numpy()
    onnx.checker.check_model(str(out_path))
    sess = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
    actual = sess.run(None, {'images': x.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-3)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    q_path = tmp_path / 'crnn_test_int8.onnx'
    quantize_dynamic(
        str(out_path), str(q_path), weight_type=QuantType.QInt8,
        op_types_to_quantize=['MatMul', 'Gemm'], per_channel=True,
        extra_options={'MatMulConstBOnly': True},
    )
    onnx.checker.check_model(str(q_path))
    q_sess = ort.InferenceSession(str(q_path), providers=['CPUExecutionProvider'])
    assert q_sess.run(None, {'images': x.numpy()})[0].shape == actual.shape


def test_vietocr_onnx_export_roundtrip_matches_pytorch(tmp_path):
    torch = pytest.importorskip('torch')
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from bench.export_baseline_onnx import VietOCROnnxWrapper
    from dfd.baselines import VietOCRAdapter

    try:
        adapter = VietOCRAdapter(pretrained=False).eval()
    except FileNotFoundError:
        pytest.skip('Upstream VietOCR cache not available in this environment')

    torch.manual_seed(0)
    wrapper = VietOCROnnxWrapper(adapter, max_steps=26).eval()
    x = torch.randn(1, 3, 32, 128)
    out_path = tmp_path / 'vietocr_test.onnx'
    meta = {
        'decode_type': 'vietocr_ar',
        'vocab_i2c': {str(k): v for k, v in adapter.vocab.i2c.items()},
        'eos_id': int(adapter.vocab.eos),
    }

    with torch.inference_mode():
        # Verify wrapper also accepts batch > 1 in PyTorch without hardcoded batch=1 failure
        batch_logits = wrapper(torch.randn(2, 3, 32, 128))
        assert batch_logits.shape == (2, 26, len(adapter.vocab))

        torch.onnx.export(
            wrapper,
            x,
            str(out_path),
            opset_version=17,
            input_names=['images'],
            output_names=['logits'],
            do_constant_folding=True,
        )
        expected = wrapper(x).numpy()
        original = adapter.predict(x)[0]

    onnx.checker.check_model(str(out_path))
    sess = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
    actual = sess.run(None, {'images': x.numpy()})[0]
    assert actual.shape == (1, 26, len(adapter.vocab))
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-3)
    assert decode_baseline_logits(actual[0], meta) == original

    from onnxruntime.quantization import QuantType, quantize_dynamic
    q_path = tmp_path / 'vietocr_test_int8.onnx'
    quantize_dynamic(
        str(out_path), str(q_path), weight_type=QuantType.QInt8,
        op_types_to_quantize=['MatMul', 'Gemm'], per_channel=True,
        extra_options={'MatMulConstBOnly': True},
    )
    onnx.checker.check_model(str(q_path))
    q_sess = ort.InferenceSession(str(q_path), providers=['CPUExecutionProvider'])
    assert q_sess.run(None, {'images': x.numpy()})[0].shape == actual.shape
