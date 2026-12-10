# Third-party sources and attribution

No upstream PARSeq, VietOCR, VietTDR implementation, pretrained checkpoint, or VinText image dataset is vendored in this repository.

## Pinned upstream repositories

1. **PARSeq** (<https://github.com/baudm/parseq>, Apache-2.0)
   - Imported from a separate checkout pinned to `1902db043c029a7e03a3818c616c06600af574be`.
   - Provides the ViT encoder, permutation language modeling decoder, AdamW/OneCycleLR training recipe, and pretrained English PARSeq-S checkpoint (URL and SHA-256 recorded in `docs/TEACHER.md` and each run's `initialization.json`).
   - Preserve upstream `LICENSE` and `NOTICE` in the external checkout.

2. **VietOCR** (<https://github.com/pbcquoc/vietocr>)
   - Imported from a separate checkout pinned to `fe8c3a7fc714aec57ab81cec844eb3adf0c1636c` for the E1 `vgg_seq2seq` baseline.
   - Pretrained `vgg_seq2seq.pth` (`https://vocr.vn/data/vietocr/vgg_seq2seq.pth`) is verified by SHA-256 `0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db` in `dfd/baselines.py`.

3. **VietTDR** (<https://github.com/maituduy/VietTDR>, research code, snapshot `3cbebf4305c4b386f357b34733dc10d9cae7f132`)
   - Not imported or copied. Only the idea of parallel base/modifier/tone heads with validity-constrained composition is reused; `dfd/heads.py` is our own implementation for PARSeq.

## Own implementations of published baselines

- **CRNN** (Shi, Bai and Yao, TPAMI 2017): CNN + 2-layer BiLSTM-256 + CTC, written from scratch in `dfd/baselines.py` and trained from scratch (no pretrained weights).

## Dataset and method references

- **VinText:** Nguyen et al. (CVPR 2021), *"Dictionary-guided Scene Text Recognition"*. Raw images, word crops, and transcripts are kept outside Git and must not be redistributed publicly.
- **Knowledge Distillation:** Hinton, Vinyals, and Dean (2015), *"Distilling the Knowledge in a Neural Network"*.
- **Structural Knowledge Distillation:** Wang et al. (ACL-IJCNLP 2021), *"Structural Knowledge Distillation: Tractably Distilling Information for Structured Predictor"*. Its marginal-distillation principle is adapted to Vietnamese base/modifier/tone decomposition in `dfd/distill.py`.

## Runtime dependencies

- Scaffold/test dependencies: `requirements.txt`, `requirements-dev.txt`.
- Dataset notebooks: `requirements-data.in`.
- Training dependencies: `requirements-teacher.txt`, `requirements-train.in`.
- E1 baselines (VietOCR/CRNN): `requirements-baselines.txt`.
- ONNX export, quantization and CPU benchmark: `requirements-bench.txt`.
- CPU serving demo dependencies (no PyTorch): `serve/requirements.in` (`fastapi`, `uvicorn`, `onnxruntime`, `pillow`, `numpy`, `python-multipart`).

## Trained models

Checkpoints and ONNX exports produced by this project are not in Git; see `CHECKPOINTS.md`.
