"""FastAPI CPU serving demo for exported Vi-DFD / PARSeq / CRNN / VietOCR ONNX models."""

from contextlib import asynccontextmanager
import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from serve.inference import OnnxRecognizer, decode_logits, infer_decode_type, preprocess_image  # noqa: F401

DEFAULT_MODEL_PATH = "/models/model.onnx"


def _resolve_model_config() -> tuple[Path, Path | None, int]:
    raw_model = os.environ.get("VI_DFD_MODEL_PATH") or os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH
    raw_meta = os.environ.get("VI_DFD_META_PATH") or os.environ.get("META_PATH")
    threads = int(os.environ.get("VI_DFD_THREADS") or os.environ.get("OMP_NUM_THREADS") or "4")
    return Path(raw_model), (Path(raw_meta) if raw_meta else None), threads


def _load_recognizer_into_state(app_instance: FastAPI) -> None:
    model_path, meta_path, threads = _resolve_model_config()
    app_instance.state.model_path = str(model_path)
    app_instance.state.threads = threads
    try:
        app_instance.state.recognizer = OnnxRecognizer(model_path, meta_path=meta_path, threads=threads)
        app_instance.state.load_error = None
    except Exception as exc:  # pragma: no cover - verified via explicit degraded tests
        app_instance.state.recognizer = None
        app_instance.state.load_error = str(exc)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    _load_recognizer_into_state(app_instance)
    yield


app = FastAPI(
    title="Vi-DFD Vietnamese Word Recognizer",
    version="1.0.0",
    description="CPU ONNX Runtime demo for Diacritic-Factorized Distillation (PARSeq-Ti / CRNN / VietOCR).",
    lifespan=lifespan,
)


DEMO_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Vi-DFD — Vietnamese Scene Text Recognition Demo</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 680px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; background: #f9fafb; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,.05); }
    h1 { margin-top: 0; font-size: 1.4rem; }
    .meta { font-size: 0.9rem; color: #4b5563; margin-bottom: 1rem; }
    .row { display: flex; gap: 0.75rem; align-items: center; flex-wrap: wrap; margin: 1rem 0; }
    button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 0.6rem 1.1rem; font-size: 0.95rem; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #preview { max-width: 100%; max-height: 120px; border: 1px dashed #cbd5e1; border-radius: 6px; display: none; margin-top: 0.75rem; image-rendering: pixelated; }
    .result { margin-top: 1.25rem; padding: 1rem; border-radius: 8px; background: #f3f4f6; display: none; }
    .pred { font-size: 1.8rem; font-weight: 700; color: #111827; margin: 0.25rem 0; }
    .err { color: #b91c1c; }
    code { background: #e5e7eb; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.85rem; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Vi-DFD — Nhận dạng từ tiếng Việt (ONNX CPU)</h1>
    <div id="status" class="meta">Đang kiểm tra model...</div>
    <form id="form">
      <div class="row">
        <input id="file" type="file" name="image" accept="image/*" required />
        <button id="btn" type="submit">Nhận dạng</button>
      </div>
      <img id="preview" alt="Word crop preview" />
    </form>
    <div id="result" class="result"></div>
  </div>
  <script>
    async function checkHealth() {
      const el = document.getElementById('status');
      try {
        const r = await fetch('/health');
        const d = await r.json();
        if (d.model_loaded) {
          el.innerHTML = `Model: <code>${d.model}</code> · Precision: <code>${d.precision}</code> · Decode: <code>${d.decode_type}</code> · CPU threads: <code>${d.threads}</code>`;
        } else {
          el.innerHTML = `<span class="err">Chưa nạp được model (${d.error || d.model_path})</span>`;
        }
      } catch (e) {
        el.innerHTML = `<span class="err">Không kết nối được /health</span>`;
      }
    }
    const fileInput = document.getElementById('file');
    const preview = document.getElementById('preview');
    fileInput.addEventListener('change', () => {
      const f = fileInput.files[0];
      if (!f) { preview.style.display = 'none'; return; }
      preview.src = URL.createObjectURL(f);
      preview.style.display = 'block';
    });
    document.getElementById('form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const f = fileInput.files[0];
      if (!f) return;
      const btn = document.getElementById('btn');
      const res = document.getElementById('result');
      btn.disabled = true;
      res.style.display = 'block';
      res.textContent = 'Đang chạy suy luận ONNX CPU...';
      try {
        const fd = new FormData();
        fd.append('image', f);
        const r = await fetch('/recognize', { method: 'POST', body: fd });
        const d = await r.json();
        if (!r.ok) {
          res.innerHTML = `<span class="err">Lỗi ${r.status}: ${d.detail || JSON.stringify(d)}</span>`;
        } else {
          res.innerHTML = `
            <div>Kết quả dự đoán:</div>
            <div class="pred">${d.text || '(rỗng)'}</div>
            <div class="meta">Confidence: <code>${(d.confidence * 100).toFixed(2)}%</code> · Latency (ONNX CPU): <code>${d.inference_ms} ms</code></div>
          `;
        }
      } catch (e) {
        res.innerHTML = `<span class="err">Lỗi gọi API: ${e}</span>`;
      } finally {
        btn.disabled = false;
      }
    });
    checkHealth();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return DEMO_HTML


@app.get("/health")
def health():
    recognizer: OnnxRecognizer | None = getattr(app.state, "recognizer", None)
    if recognizer is None:
        return {
            "status": "degraded",
            "model_loaded": False,
            "model_path": getattr(app.state, "model_path", DEFAULT_MODEL_PATH),
            "onnxruntime": ort.__version__,
            "error": getattr(app.state, "load_error", "Model not loaded"),
        }
    return {
        "status": "ok",
        "model_loaded": True,
        "model": recognizer.model_path.name,
        "model_path": str(recognizer.model_path),
        "precision": recognizer.precision,
        "decode_type": recognizer.decode_type,
        "threads": recognizer.threads,
        "onnxruntime": ort.__version__,
    }


@app.post("/recognize")
async def recognize(image: UploadFile = File(...)):
    recognizer: OnnxRecognizer | None = getattr(app.state, "recognizer", None)
    if recognizer is None:
        detail = getattr(app.state, "load_error", None) or "ONNX model is not loaded; set MODEL_PATH"
        raise HTTPException(status_code=503, detail=detail)

    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file upload")
    try:
        pil_image = Image.open(io.BytesIO(payload))
        pil_image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    return recognizer.predict_image(pil_image)
