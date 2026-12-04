"""Pure ONNX Runtime CPU inference and decoding for Vi-DFD / PARSeq / CRNN / VietOCR."""

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

INPUT_WIDTH = 128
INPUT_HEIGHT = 32


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Match dfd.teacher_data.image_transform(False): RGB, BICUBIC 32x128, [-1, 1] NCHW."""
    rgb = image.convert("RGB").resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def infer_decode_type(meta: dict[str, Any]) -> str:
    decode_type = meta.get("decode_type")
    if decode_type in ("ctc", "vietocr_ar", "parseq"):
        return str(decode_type)
    if "characters" in meta:
        return "parseq"
    raise ValueError(f"Unsupported or missing decode metadata: keys={sorted(meta.keys())}")


def decode_logits(logits: np.ndarray, meta: dict[str, Any]) -> tuple[str, float]:
    """Decode (T, V) logits using exported sidecar JSON metadata; return (text, confidence)."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (T, V), got shape {logits.shape}")
    probs = _softmax(logits.astype(np.float32))
    ids = np.argmax(logits, axis=-1).tolist()
    max_probs = np.max(probs, axis=-1).tolist()
    decode_type = infer_decode_type(meta)

    if decode_type == "ctc":
        characters = meta["characters"]
        chars: list[str] = []
        step_probs: list[float] = []
        previous = None
        for token, prob in zip(ids, max_probs):
            t = int(token)
            if t and t != previous:
                chars.append(characters[t - 1])
                step_probs.append(float(prob))
            previous = t
        conf = float(np.mean(step_probs)) if step_probs else 1.0
        return "".join(chars), conf

    if decode_type == "vietocr_ar":
        vocab_i2c = meta["vocab_i2c"]
        eos_id = int(meta["eos_id"])
        chars = []
        step_probs = []
        for token, prob in zip(ids, max_probs):
            t = int(token)
            step_probs.append(float(prob))
            if t == eos_id:
                break
            chars.append(vocab_i2c[str(t)] if t >= 4 else "\ufffd")
        conf = float(np.mean(step_probs)) if step_probs else 1.0
        return "".join(chars), conf

    # PARSeq fixed-horizon AR + refinement: EOS is class 0 ("[E]").
    characters = meta["characters"]
    chars = []
    step_probs = []
    for token, prob in zip(ids, max_probs):
        t = int(token)
        step_probs.append(float(prob))
        if t == 0:
            break
        chars.append(characters[t])
    conf = float(np.mean(step_probs)) if step_probs else 1.0
    return "".join(chars), conf


class OnnxRecognizer:
    """Thread-configured CPU ONNX Runtime recognizer for batch-1 word crops."""

    def __init__(self, model_path: Path, meta_path: Path | None = None, threads: int = 4):
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path) if meta_path is not None else self.model_path.with_suffix(".json")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"ONNX metadata JSON not found: {self.meta_path}")

        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.decode_type = infer_decode_type(self.meta)
        self.precision = str(self.meta.get("precision", "unknown"))
        self.threads = max(1, int(threads))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_image(self, image: Image.Image) -> dict[str, Any]:
        tensor = preprocess_image(image)
        started = time.perf_counter()
        logits = self.session.run(None, {self.input_name: tensor})[0]
        inference_ms = (time.perf_counter() - started) * 1000.0
        text, confidence = decode_logits(logits[0], self.meta)
        return {
            "text": text,
            "confidence": round(confidence, 6),
            "inference_ms": round(inference_ms, 3),
            "precision": self.precision,
            "decode_type": self.decode_type,
            "model": self.model_path.name,
        }
