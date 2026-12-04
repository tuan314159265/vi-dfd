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

## Dataset and method references

- **VinText:** Nguyen et al. (CVPR 2021), *"Dictionary-guided Scene Text Recognition"*. Raw images, word crops, and transcripts are kept outside Git and must not be redistributed publicly.
- **Knowledge Distillation:** Hinton, Vinyals, and Dean (2015), *"Distilling the Knowledge in a Neural Network"*.
- **Structural / Marginal Knowledge Distillation:** Inherited marginalization principle adapted to Vietnamese base/modifier/tone decomposition in `dfd/distill.py`.
- **VietTDR:** Inherited factorized Vietnamese character-head concept; implemented independently for PARSeq in `dfd/heads.py`.

## Runtime dependencies

- Scaffold/test dependencies: `requirements.txt`, `requirements-dev.txt`.
- Training dependencies: `requirements-teacher.txt`, `requirements-train.in`.
- CPU serving demo dependencies (no PyTorch): `serve/requirements.in` (`fastapi`, `uvicorn`, `onnxruntime`, `pillow`, `numpy`, `python-multipart`).
