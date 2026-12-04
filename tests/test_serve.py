import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def test_preprocess_matches_torchvision_image_transform():
    torch = pytest.importorskip("torch")
    from dfd.teacher_data import image_transform
    from serve.inference import preprocess_image

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(48, 160, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    got = preprocess_image(img)
    expected = image_transform(False)(img).unsqueeze(0).numpy()

    assert got.shape == (1, 3, 32, 128)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, atol=1e-6, rtol=1e-6)


def test_decode_logits_parseq_ctc_and_vietocr():
    from serve.inference import decode_logits

    # PARSeq: EOS = 0, characters[0] = "[E]"
    parseq_logits = np.array(
        [[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0], [5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    text, conf = decode_logits(parseq_logits, {"characters": ["[E]", "t", "ế", "x"]})
    assert text == "tế"
    assert 0.9 < conf <= 1.0

    # CRNN CTC: blank = 0, collapse repeats
    ctc_logits = np.array(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        dtype=np.float32,
    )
    text, conf = decode_logits(ctc_logits, {"decode_type": "ctc", "characters": ["đ", "ẹp"]})
    assert text == "đẹp"
    assert 0.9 < conf <= 1.0

    # VietOCR AR: stop at eos_id=2, reserved < 4 -> U+FFFD
    v_logits = np.zeros((3, 6), dtype=np.float32)
    v_logits[0, 4] = 5.0
    v_logits[1, 5] = 5.0
    v_logits[2, 2] = 5.0
    text, conf = decode_logits(
        v_logits,
        {
            "decode_type": "vietocr_ar",
            "eos_id": 2,
            "vocab_i2c": {"0": "<pad>", "1": "<sos>", "2": "<eos>", "3": "*", "4": "á", "5": "o"},
        },
    )
    assert text == "áo"
    assert 0.9 < conf <= 1.0


def test_onnx_recognizer_roundtrip_without_fastapi(tmp_path):
    torch = pytest.importorskip("torch")
    from dfd.baselines import CRNN
    from serve.inference import OnnxRecognizer

    torch.manual_seed(0)
    model = CRNN("aấđ").eval()
    onnx_path = tmp_path / "crnn_rec.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            torch.randn(1, 3, 32, 128),
            str(onnx_path),
            opset_version=17,
            input_names=["images"],
            output_names=["logits"],
            do_constant_folding=True,
        )
    onnx_path.with_suffix(".json").write_text(
        json.dumps({"variant": "crnn", "decode_type": "ctc", "precision": "fp32", "characters": list("aấđ")}),
        encoding="utf-8",
    )

    rec = OnnxRecognizer(onnx_path, threads=2)
    out = rec.predict_image(Image.new("RGB", (96, 32), color=(200, 200, 200)))
    assert isinstance(out["text"], str)
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["inference_ms"] > 0.0
    assert out["decode_type"] == "ctc"


def test_fastapi_endpoints_with_exported_crnn_onnx(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    torch = pytest.importorskip("torch")
    from fastapi.testclient import TestClient

    from dfd.baselines import CRNN
    from serve.app import app

    torch.manual_seed(0)
    model = CRNN("aấđ").eval()
    onnx_path = tmp_path / "tiny_crnn.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            torch.randn(1, 3, 32, 128),
            str(onnx_path),
            opset_version=17,
            input_names=["images"],
            output_names=["logits"],
            do_constant_folding=True,
        )
    onnx_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "variant": "crnn",
                "decode_type": "ctc",
                "precision": "fp32",
                "characters": list("aấđ"),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_PATH", str(onnx_path))
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Vi-DFD" in r_home.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is True
        assert health_body["decode_type"] == "ctc"

        buf = io.BytesIO()
        Image.new("RGB", (96, 32), color=(240, 240, 240)).save(buf, format="PNG")
        r_rec = client.post("/recognize", files={"image": ("crop.png", buf.getvalue(), "image/png")})
        assert r_rec.status_code == 200
        body = r_rec.json()
        assert isinstance(body["text"], str)
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["inference_ms"] > 0.0

        r_bad = client.post("/recognize", files={"image": ("bad.txt", b"not-an-image", "text/plain")})
        assert r_bad.status_code == 400


def test_fastapi_degraded_returns_503_when_model_missing(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from serve.app import app

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.onnx"))
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "degraded"
        assert r_health.json()["model_loaded"] is False

        buf = io.BytesIO()
        Image.new("RGB", (64, 32)).save(buf, format="PNG")
        r_rec = client.post("/recognize", files={"image": ("crop.png", buf.getvalue(), "image/png")})
        assert r_rec.status_code == 503
