# E4 / E6 ONNX Export, Dynamic INT8 & Single-Session CPU Benchmark — 01/12/2026

Complete summary covering all **30 ONNX tasks** (15 checkpoints × 2 precisions: `fp32` and `int8_dynamic`):
- **26 PARSeq tasks** (from `feat/onnx-cpu`): `teacher_s42` plus seeds `42, 43, 44` for `ti_ce`, `ti_factorized`, `ti_kd`, and `ti_dfd`.
- **4 E1 baseline tasks** (added on `feat/onnx-baselines`): `crnn_s42` (single-pass CNN–2×BiLSTM–CTC, 64 time steps) and `vietocr_s42` (`vgg_seq2seq`, fixed-horizon 26-step greedy AR).

All 30 ONNX graphs, metadata JSONs, prediction CSVs, and latency JSONs are stored outside Git in `../onnx_artifacts/`. Scored run folders live outside Git in `../vi-dfd-onnx/results/runs/` (26 PARSeq runs) and `results/runs/` (4 baseline E6 runs), each evaluated on all 7,201 `test` and 10,068 `unseen_test` samples across all 4 subsets under Decision 4 metrics (`eval.py --predictions-dir`).

All **30 CPU latency JSONs** were measured sequentially in one uninterrupted CPU session (`2026-12-01 15:40:05`–`15:43:16 +07:00`, span 3.2 min) using ONNX Runtime 1.20.1 (`CPUExecutionProvider`, batch 1, input `1×3×32×128`, 4 intra-op threads, 1 inter-op thread, sequential execution, 50 warm-up runs, median of 500 timed runs). File sizes below are reported in **MiB** (`bytes / 1024²`) for consistency with `docs/ONNX_PROGRESS.md`.

## Summary by variant (mean ± SD across 3 seeds; single-seed models reported as point values)

| Variant | Precision | Seeds | ONNX size (MiB) | Test word acc (%) | Unseen word acc (%) | Test tone ER (%) | Median CPU latency (ms) | Speedup (FP32→INT8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `teacher` (PARSeq-S) | FP32 | 1 | 93.24 | 84.60 | 87.79 | 2.20 | 30.075 | — |
| `teacher` (PARSeq-S) | INT8 dynamic | 1 | 34.07 | 84.59 | 87.82 | 2.20 | 18.543 | 1.62× |
| `ti_ce` (PARSeq-Ti) | FP32 | 3 | 24.85 | 82.66 ± 0.48 | 85.63 ± 0.26 | 2.40 ± 0.07 | 11.069 ± 0.706 | — |
| `ti_ce` (PARSeq-Ti) | INT8 dynamic | 3 | 10.25 | 82.64 ± 0.56 | 85.53 ± 0.25 | 2.39 ± 0.10 | 8.361 ± 0.446 | 1.32× |
| `ti_factorized` (PARSeq-Ti) | FP32 | 3 | 24.82 | 82.63 ± 0.10 | 85.72 ± 0.13 | 2.29 ± 0.04 | 11.677 ± 0.343 | — |
| `ti_factorized` (PARSeq-Ti) | INT8 dynamic | 3 | 10.20 | 82.62 ± 0.08 | 85.76 ± 0.16 | 2.31 ± 0.05 | 8.991 ± 0.336 | 1.30× |
| `ti_kd` (PARSeq-Ti) | FP32 | 3 | 24.85 | 82.74 ± 0.48 | 85.47 ± 0.34 | 2.43 ± 0.21 | 11.793 ± 0.178 | — |
| `ti_kd` (PARSeq-Ti) | INT8 dynamic | 3 | 10.25 | 82.64 ± 0.43 | 85.45 ± 0.43 | 2.46 ± 0.21 | 8.902 ± 0.331 | 1.32× |
| `ti_dfd` (PARSeq-Ti) | FP32 | 3 | 24.82 | 82.75 ± 0.12 | 86.06 ± 0.14 | 2.26 ± 0.05 | 11.230 ± 0.230 | — |
| `ti_dfd` (PARSeq-Ti) | INT8 dynamic | 3 | 10.20 | 82.71 ± 0.18 | 86.06 ± 0.09 | 2.26 ± 0.02 | 8.478 ± 0.242 | 1.32× |
| `crnn` (CNN–2×BiLSTM–CTC) | FP32 | 1 | 20.66 | 58.13 | 61.30 | 3.81 | 6.451 | — |
| `crnn` (CNN–2×BiLSTM–CTC) | INT8 dynamic | 1 | 20.33 | 58.13 | 61.27 | 3.81 | 6.500 | 0.99× |
| `vietocr` (`vgg_seq2seq`) | FP32 | 1 | 85.43 | 79.60 | 83.10 | 2.45 | 21.515 | — |
| `vietocr` (`vgg_seq2seq`) | INT8 dynamic | 1 | 85.54 | 79.60 | 83.11 | 2.46 | 22.420 | 0.96× |

## Full 30-task results (E4 accuracy & single-session E6 CPU latency)

| Checkpoint | Precision | Test all (%) | Test heavy (%) | Unseen all (%) | Base ER (%) | Mod ER (%) | Tone ER (%) | Size (MiB) | Median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `teacher_s42` | FP32 | 84.5994 | 84.6678 | 87.7930 | 4.0069 | 1.3269 | 2.1991 | 93.24 | 30.075 |
| `teacher_s42` | INT8 dynamic | 84.5855 | 84.4974 | 87.8228 | 3.9770 | 1.3083 | 2.2028 | 34.07 | 18.543 |
| `ti_ce_s42` | FP32 | 82.1275 | 82.6235 | 85.5483 | 4.4653 | 1.6139 | 2.4749 | 24.85 | 10.778 |
| `ti_ce_s42` | INT8 dynamic | 82.0303 | 82.6235 | 85.5085 | 4.4318 | 1.5617 | 2.4898 | 10.25 | 8.250 |
| `ti_ce_s43` | FP32 | 83.0718 | 84.4974 | 85.9257 | 4.4430 | 1.5058 | 2.3333 | 24.85 | 10.554 |
| `ti_ce_s43` | INT8 dynamic | 83.1412 | 84.3271 | 85.7966 | 4.3684 | 1.5207 | 2.3035 | 10.25 | 7.981 |
| `ti_ce_s44` | FP32 | 82.7663 | 83.3049 | 85.4291 | 4.2491 | 1.4462 | 2.3780 | 24.85 | 11.874 |
| `ti_ce_s44` | INT8 dynamic | 82.7524 | 83.3049 | 85.2900 | 4.2566 | 1.5096 | 2.3631 | 10.25 | 8.853 |
| `ti_factorized_s42` | FP32 | 82.6135 | 83.4753 | 85.7767 | 4.4541 | 1.2859 | 2.2998 | 24.82 | 11.484 |
| `ti_factorized_s42` | INT8 dynamic | 82.5441 | 82.7939 | 85.7966 | 4.4653 | 1.3195 | 2.3035 | 10.20 | 8.607 |
| `ti_factorized_s43` | FP32 | 82.5302 | 84.3271 | 85.5781 | 4.4914 | 1.4387 | 2.2513 | 24.82 | 11.474 |
| `ti_factorized_s43` | INT8 dynamic | 82.5996 | 84.3271 | 85.5781 | 4.5100 | 1.4462 | 2.2737 | 10.20 | 9.137 |
| `ti_factorized_s44` | FP32 | 82.7385 | 82.7939 | 85.8164 | 4.3200 | 1.3717 | 2.3258 | 24.82 | 12.073 |
| `ti_factorized_s44` | INT8 dynamic | 82.7107 | 82.6235 | 85.8959 | 4.2417 | 1.3381 | 2.3668 | 10.20 | 9.229 |
| `ti_kd_s42` | FP32 | 82.2802 | 82.9642 | 85.5085 | 4.4541 | 1.6102 | 2.5085 | 24.85 | 11.860 |
| `ti_kd_s42` | INT8 dynamic | 82.2525 | 83.1346 | 85.5185 | 4.4355 | 1.6102 | 2.5197 | 10.25 | 9.248 |
| `ti_kd_s43` | FP32 | 83.2384 | 85.0085 | 85.7966 | 4.3386 | 1.5990 | 2.1917 | 24.85 | 11.928 |
| `ti_kd_s43` | INT8 dynamic | 83.0996 | 85.1789 | 85.8462 | 4.3460 | 1.6177 | 2.2252 | 10.25 | 8.589 |
| `ti_kd_s44` | FP32 | 82.6968 | 84.3271 | 85.1112 | 4.4020 | 1.5841 | 2.5942 | 24.85 | 11.591 |
| `ti_kd_s44` | INT8 dynamic | 82.5580 | 84.1567 | 84.9921 | 4.4280 | 1.5729 | 2.6352 | 10.25 | 8.871 |
| `ti_dfd_s42` | FP32 | 82.8913 | 83.4753 | 86.0648 | 4.3870 | 1.2486 | 2.3072 | 24.82 | 11.487 |
| `ti_dfd_s42` | INT8 dynamic | 82.9190 | 83.4753 | 86.0946 | 4.3833 | 1.2486 | 2.2886 | 10.20 | 8.731 |
| `ti_dfd_s43` | FP32 | 82.6830 | 84.1567 | 86.2038 | 4.3721 | 1.4276 | 2.2401 | 24.82 | 11.162 |
| `ti_dfd_s43` | INT8 dynamic | 82.6413 | 83.3049 | 86.1343 | 4.3945 | 1.4052 | 2.2476 | 10.20 | 8.249 |
| `ti_dfd_s44` | FP32 | 82.6691 | 83.6457 | 85.9158 | 4.4169 | 1.4909 | 2.2215 | 24.82 | 11.043 |
| `ti_dfd_s44` | INT8 dynamic | 82.5719 | 83.8160 | 85.9654 | 4.4467 | 1.5021 | 2.2587 | 10.20 | 8.454 |
| `crnn_s42` | FP32 | 58.1308 | 63.2027 | 61.3031 | 8.7890 | 2.7321 | 3.8093 | 20.66 | 6.451 |
| `crnn_s42` | INT8 dynamic | 58.1308 | 63.0324 | 61.2733 | 8.7666 | 2.7284 | 3.8056 | 20.33 | 6.500 |
| `vietocr_s42` | FP32 | 79.6001 | 85.1789 | 83.1049 | 5.9637 | 1.4350 | 2.4526 | 85.43 | 21.515 |
| `vietocr_s42` | INT8 dynamic | 79.6001 | 85.1789 | 83.1148 | 5.9786 | 1.4648 | 2.4600 | 85.54 | 22.420 |

## Key observations & caveats

- **Exact baseline parameter counts (PyTorch `sum(p.numel())`):** `crnn_s42` has **5,414,885** trainable parameters (2,437 BatchNorm buffers); `vietocr_s42` (`vgg_seq2seq`) has **22,371,113** trainable parameters (11,024 BatchNorm buffers).
- **FP32 parity:** Both baselines verified on 32 real validation crops with exact decoded string match against native PyTorch (`crnn_s42` max abs logit error `9.54e-6`; `vietocr_s42` `8.68e-5`). On all 17,269 held-out words (`test` + `unseen_test`), FP32 ONNX reproduces E1 PyTorch word accuracy within `≤ 0.01%` (`vietocr`: `79.60%` / `83.10%` exact; `crnn`: `58.14% → 58.13%` on `test`, `61.29% → 61.30%` on `unseen_test`).
- **Pareto frontier (Accuracy–Size–Latency):** `ti_dfd` INT8 (`82.71%` test, `86.06%` unseen, `10.20 MiB`, `8.478 ms`) dominates `vietocr` (`+3.11 pp` test, `+2.95 pp` unseen, **8.4× smaller**, **2.5–2.6× faster**) and is **9.1× smaller** and **3.55× faster** than `teacher` FP32 (`30.075 ms`). `crnn` FP32 is fastest (`6.451 ms`, non-autoregressive CTC), but remains **2× larger** than `ti_dfd` INT8 and loses **24.6 pp** word accuracy.
- **Why dynamic INT8 (`MatMul`/`Gemm`) speeds up PARSeq but not CRNN / VietOCR:** Transformer weights and FLOPs are dominated by constant-weight linear projections (`MatMul`/`Gemm`), yielding **2.4–2.7×** size reduction and **1.30–1.62×** CPU speedup with negligible accuracy loss (`≤ 0.10 pp`). In contrast, `crnn` (`Conv2d` + `BiLSTM`) and `vietocr` (`VGG Conv2d` + `BiGRU`) execute most parameters inside `Conv`, `LSTM`, and `GRU` operators that stay in FP32 under `MatMul`/`Gemm`-only mixed-precision dynamic quantization, leaving model size virtually unchanged and adding slight dynamic quantization overhead (`0.99×` / `0.96×`).
- **Timing comparability:** All 30 latencies measure the full static ONNX graph excluding image preprocessing and string decoding; PARSeq and VietOCR use fixed-horizon decoding (25 characters + EOS, no early stopping), while CRNN runs a single 64-step pass.
- **Run IDs (new E6 baseline runs):**
  - `crnn_s42` FP32: `20261201T083548Z_crnn_s42_bf7e8388`
  - `crnn_s42` INT8: `20261201T083552Z_crnn_s42_8b9940ab`
  - `vietocr_s42` FP32: `20261201T083554Z_vietocr_s42_99ed97ee`
  - `vietocr_s42` INT8: `20261201T083555Z_vietocr_s42_dbe80e59`
