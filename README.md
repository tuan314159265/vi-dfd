# Vi-DFD

**Diacritic-Factorized Distillation for Lightweight Vietnamese Scene Text Recognition**  
BTL Deep Learning, HCMUT. Research proposal: **PARSeq-S → PARSeq-Ti** on Vietnamese word crops.

## Status

All core training, evaluation, ONNX export/quantization, CPU benchmarking, and serving components are implemented (datasets, checkpoints, and ONNX binaries stay outside Git):

- **Data pipeline (Jupyter notebooks `01 → 04`):** VinText overview, perspective word cropping with NFC normalization, EDA, duplicate-grouped splitting (SHA-256 + 64-bit pHash), frozen evaluation subsets, and LMDB export (`23,269 / 2,507 / 7,201 / 10,068` crops across `train / val / test / unseen_test`). Reference hashes are frozen in `configs/data_reference.json`.
- **Vocabulary, factorized head & DFD loss:** 229-class Vietnamese table (`dfd/vietchar.py`), factorized output head with masked valid-character composition (`dfd/heads.py`), marginal/joint KD & DFD losses (`dfd/distill.py`), and shared-permutation PARSeq distillation (`dfd/parseq_kd.py`).
- **Training & baselines:** Teacher PARSeq-S (`dfd/teacher.py`, best val **88.67%** at epoch 18; [docs/RESULTS_E1_TEACHER.md](docs/RESULTS_E1_TEACHER.md)), student PARSeq-Ti variants (`dfd/student.py`, `train.py`), and E1 CRNN (`5,414,885` params) + VietOCR `vgg_seq2seq` (`22,371,113` params) baselines (`dfd/baselines.py`; [docs/RESULTS_E1_BASELINES.md](docs/RESULTS_E1_BASELINES.md)).
- **Shared evaluation:** Decision 4 metrics (case-insensitive NFC word accuracy, 1-NED, micro Base/Modifier/Tone ER, separate insertions/deletions, 6×6 tone confusion) in `dfd/metrics.py`, `dfd/evaluation.py`, and `eval.py`.
- **ONNX export, dynamic INT8, E4 bootstrap & E6 CPU latency:** `bench/` scripts cover batch-1 opset-17 export, dynamic INT8 (`MatMul`/`Gemm`) quantization, CSV prediction export, paired word-level bootstrap CIs, and same-machine single-session CPU timing across all 30 models (see PR #7 & PR #9).
- **CPU Demo (`serve/`):** FastAPI + ONNX Runtime CPU service (`/`, `/health`, `/recognize`) supporting exported PARSeq, CRNN, and VietOCR ONNX models, packaged in `serve/Dockerfile` without PyTorch dependencies.

## Setup and smoke check

Python 3.12+; no GPU is required for scaffold checks.

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_scaffold.py
python train.py --config configs/runs/E2/ti_dfd_s42.yaml --check-config
```

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_scaffold.py
python train.py --config configs/runs/E2/ti_dfd_s42.yaml --check-config
```

For the dataset notebooks, install the additional dependencies in the **same Python/kernel environment** if they are not already installed:

```powershell
python -m pip install -r requirements-data.in
```

Prepare an artifact directory **after committing** code/config changes:

```bash
python train.py --config configs/runs/E2/ti_dfd_s42.yaml --prepare-run
```

`--prepare-run` writes `resolved.yaml`, `metadata.json`, `run.csv`, an empty `metrics.csv` with headers, and `environment.txt` under `results/runs/<run_id>/`. The recorded status is `prepared`; it **never trains a model** or invents scores. A clean Git working tree is required so the full commit hash identifies the source.

Model dependencies in `requirements-train.in` are an **unlocked draft**, not a validated GPU environment. Resolve and lock them when integrating a pinned PARSeq revision. Scaffold dependencies are pinned in `requirements.txt`.

## Layout

```text
vi-dfd/
├── configs/                 # standalone YAML per planned run; manifest + tuning policy
├── dfd/
│   ├── vietchar.py          # 229-class vocabulary, decomposition/composition, marginalization matrices
│   ├── heads.py             # factorized head with masked composition
│   ├── distill.py           # marginalization/DFD loss interfaces
│   ├── metrics.py           # shared evaluation interface
│   ├── config.py
│   └── runtime.py
├── train.py
├── eval.py
├── bench/                   # ONNX export, quantization, E4 bootstrap and CPU latency tools
├── serve/                   # FastAPI ONNX CPU demo (app.py, Dockerfile, requirements.in)
├── results/                 # documented CSV schema; generated artifacts ignored by Git
├── tests/
├── scripts/                 # run queue, evaluation, analysis (E2/E4/E5/E7) and consistency checks
├── docs/                    # experiment plan, per-experiment result notes, proposal notes
├── notebooks/
│   ├── 01_overview_dataset.ipynb
│   ├── 02_crop_vintext.ipynb
│   ├── 03_EDA.ipynb
│   └── 04_dataset_splitting.ipynb
├── requirements.txt
├── requirements-data.in     # unlocked notebook dependencies
└── README.md
```

The **overview, word-crop preprocessing, EDA, and dataset splitting are all carried out in Jupyter notebooks**. There are no separate data-preparation scripts; the notebooks are the only entry point.

## VinText data preparation

### Running the dataset notebooks

1. Open each actual `.ipynb` file in VS Code or Jupyter and select the same `.venv` kernel.
2. Run in order: **overview → word cropping → EDA → splitting/LMDB**.
3. Use the raw `dataset/` only as an input. Notebook-generated crops, metadata, split CSVs, reports, and LMDBs are saved under `processed/vintext_notebook/`.
4. Confirm the splitting notebook's final LMDB read-back outputs before marking the export complete.

### Local workspace (Windows)

Keep raw and processed datasets **outside** the Git repository:

```text
your_local
├── dataset/                         # original VinText; do not modify
│   ├── general_dict.txt
│   ├── vn_dictionary.txt
│   ├── labels/                     # gt_<image_id>.txt
│   ├── train_images/
│   ├── test_image/
│   └── unseen_test_images/
├── processed/
│   └── vintext_notebook/
│       ├── crops/                  # Task 1 word crops
│       ├── metadata.csv            # Task 1 word-level metadata
│       ├── crop_issues.csv         # Task 1, if generated
│       ├── splits/                 # Task 3 manifests and reports
│       │   ├── duplicates/
│       │   ├── manifests/
│       │   ├── subsets/
│       │   └── freeze_manifest.json
│       └── lmdb/                   # generated only after export
│           ├── train/
│           ├── val/
│           ├── test/
│           └── unseen_test/
└── vi-dfd/                          # Git repository
```

The folder tree under `splits/` describes the **organized notebook outputs**. A directory/file is present only after the corresponding notebook cell has run successfully.

### Dataset overview — completed in a notebook

Run the **overview notebook** with the project `.venv` selected as the Jupyter kernel. Results already observed:

| Raw split | Scene images |
|---|---:|
| Train (`train_images`) | 1,200 |
| Test (`test_image`) | 300 |
| Unseen test (`unseen_test_images`) | 500 |
| **Total** | **2,000** |

| Annotation statistic | Count |
|---|---:|
| Label files (`labels/*.txt`) | 2,000 |
| Rows with 9 comma-separated fields | 56,084 |
| Non-empty text transcripts, excluding `###` | 43,045 |
| Ignored transcripts (`###`) | 12,984 |
| Malformed rows reported by overview | 0 |
| Difference not counted as text or `###` | **55** |

The difference of **55 rows** is consistent with empty transcripts under the overview script's counting logic; confirm during preprocessing rather than labeling all 56,084 rows usable. These counts are **dataset overview statistics**, not successful crop or LMDB counts.

The annotation format is one word/text region per line:

```text
x1,y1,x2,y2,x3,y3,x4,y4,transcript
```

Example:

```text
94,10,117,10,117,41,93,41,CHẤT
```

Use `split(",", maxsplit=8)` because transcripts may contain commas. `gt_1.txt` corresponds to `im0001.jpg` by image ID; validate matches and coordinates as part of preprocessing.

### Task 1 — Word-crop preprocessing (notebook)

The **word-crop notebook** implements this pipeline:

1. Read image/annotation pairs by `image_id`.
2. Skip `###` and empty transcripts; record malformed/invalid instances.
3. Normalize text to Unicode **NFC**.
4. Apply quadrilateral perspective warp, retaining approximately **10% vertical margin**.
5. Save individual word crops and `metadata.csv` with `source_split`, `image_id`, crop path, transcript, and original word height (the notebook currently uses the column name `split` for the original split).

Downstream steps read from the notebook output root (called `<DATA_ROOT>` below):

```text
<workspace>/processed/vintext_notebook/
```

Do **not** resize all crops to a fixed PARSeq input size at this stage unless the training data-loader protocol calls for it. Verify crop quality and the recorded error log before exporting final LMDBs.

### Task 2 — EDA and data quality (notebook)

The **EDA notebook** covers analysis of:

- Character and Vietnamese diacritic-combination frequency analysis.
- Rare-combination frequency calculated **from train only**.
- Small-crop distribution and crop-quality checks.

Exact and perceptual duplicate detection on original scenes is in the splitting notebook.

EDA results should be taken from the actual notebook cell outputs and figures; this README does not invent frequencies, charts, or quality metrics.

### Task 3 — Grouped splitting, frozen subsets, LMDB

The **splitting/LMDB notebook** follows this sequence:

1. **Input validation:** read `metadata.csv`, check crop paths and original source splits.
2. **Duplicate detection:** compute SHA-256 and 64-bit pHash on original **scene images**, not word crops.
3. **Automatic grouping:** group byte-identical images and pairs with pHash Hamming distance **≤ 4**; report distance **5–8** pairs without grouping. These are heuristic thresholds, not proof of identity.
4. **Train/validation split:** split the original 1,200 train scene images approximately **90/10**, seeded with **42**, keeping confirmed/automatically linked groups together; never split word crops independently.
5. **Official evaluations:** keep the 300 test and 500 unseen-test source assignments unchanged; report cross-official-split duplicates rather than silently reassigning them.
6. **Frozen evaluation subsets:** for val/test/unseen test, create `diacritic_heavy` (≥2 marked characters), `rare_combinations` (train frequency <20), and `small_crops` (original word height <16 px).
7. **Freeze manifest:** write split counts, configuration, source metadata hash, and CSV checksums to `splits/freeze_manifest.json`.
8. **LMDB export and verification:** write `train`, `val`, `test`, `unseen_test` LMDBs and read back sample count, first image, and label.

**Duplicate reports:**

```text
splits/duplicates/
├── source_image_hashes.csv
├── sha256_exact_pairs.csv
├── phash_auto_pairs.csv
├── phash_report_pairs.csv
├── duplicate_groups.csv
└── cross_official_split_duplicates.csv
```

**Split manifests and evaluation subsets:**

```text
splits/manifests/
├── train.csv
├── val.csv
├── test.csv
├── unseen_test.csv
└── image_split_assignments.csv

splits/subsets/
├── train_diacritic_combination_counts.csv
├── val_diacritic_heavy.csv
├── val_rare_combinations.csv
├── val_small_crops.csv
├── test_diacritic_heavy.csv
├── test_rare_combinations.csv
├── test_small_crops.csv
├── unseen_test_diacritic_heavy.csv
├── unseen_test_rare_combinations.csv
└── unseen_test_small_crops.csv
```

One pHash candidate pair was reported within train (`im0478`–`im0593`) and another crossed train/unseen test (`im0894`–`im1670`), both at distance 4. The cross-split pair is a **potential evaluation leakage risk** and must remain visible in experiment reporting. Source test/unseen-test images are not moved automatically. **Decision:** keep the official assignments, disclose the pair in the report, and treat results excluding `im1670` as an optional sensitivity check.

#### LMDB key schema

Each split has an independent LMDB (typically `data.mdb` and `lock.mdb`):

| Key | Value |
|---|---|
| `num-samples` | Number of samples in this LMDB |
| `image-000000001` | Word-crop image bytes (PNG) |
| `label-000000001` | NFC transcript encoded as UTF-8 |
| `source-id-000000001` | `image_id:line_number` for tracing |

LMDB is a local key-value database; **no MySQL/PostgreSQL server is needed**. The PARSeq dataset adapter must use this exact schema or be updated together with the exporter. Existing LMDB directories are not overwritten automatically; move/backup them before a rebuild.

### Dataset reproducibility rules

- Keep the raw `dataset/` unchanged and source-image train/test/unseen assignments intact.
- Split by scene image and duplicate group, never by individual word crop.
- Fix seed and grouping thresholds; commit the small CSV/JSON manifests if redistribution terms permit, but not image data.
- Verify frozen split/subset checksums after any regeneration; checksum of manifest CSVs alone does **not** guarantee that image bytes are identical.
- Do not treat potential cross-split visual duplicates as a clean unseen benchmark without reporting the limitation.
- Clear image outputs that show VinText scenes or crops before committing a notebook; this repository is public and the dataset must not be redistributed. Manifests contain transcripts, so share them and the LMDBs privately.

## Experiments and reproducibility

- Main student seeds: **42, 43, 44**; one-seed diagnostics use **42**.
- `configs/run_manifest.csv` enumerates every run config of E1–E7; the runs actually used in the paper are listed in `results/summary/runs_used.csv`.
- Hyperparameters were selected on validation only (12 trials each for DFD and standard KD) and are locked in `configs/locked_hyperparameters.json`; `scripts/summarize_results.py` refuses main runs that differ from it.
- Teacher/student must receive identical augmentation, permutation and ground-truth context.
- Use one frozen teacher checkpoint for the main KD comparison.
- Each member prioritizes Colab Free + Kaggle. AWS is the fallback if compute/time is insufficient.
- Record actual GPU/runtime per run; measure latency centrally on the same machine/session.
- Do not concurrently append to a shared CSV from independent notebooks; collect per-run files first.

Detailed experiment notes are in [docs/proposal/00 - Tổng quan.md](docs/proposal/00%20-%20Tổng%20quan.md).  
[Implementation tasks](docs/IMPLEMENTATION.md) distinguish working utilities from pending research code.

## Reproducing data, checkpoints, experiments, and demo

### 1. Obtaining datasets and upstream checkpoints (kept outside Git)

- **VinText dataset:** Obtain the original VinText scene-text dataset from its official authors (Nguyen et al., CVPR 2021 — *"Dictionary-guided Scene Text Recognition"*). Place the unmodified archive under `<workspace>/dataset/` and run notebooks `01 → 04` to generate `<DATA_ROOT>/lmdb/` and `<DATA_ROOT>/splits/`. Verify your split hashes against `configs/data_reference.json` using `python scripts/check_data.py --data-root <DATA_ROOT>`.
- **Upstream PARSeq (pinned commit):**
  ```bash
  git clone https://github.com/baudm/parseq ~/.cache/vi-dfd/parseq
  git -C ~/.cache/vi-dfd/parseq checkout 1902db043c029a7e03a3818c616c06600af574be
  ```
  Pretrained English PARSeq-S weights are downloaded automatically via PyTorch Hub on first run and verified by SHA-256 (see [docs/TEACHER.md](docs/TEACHER.md)).
- **Upstream VietOCR (for E1 baseline, pinned commit):**
  ```bash
  git clone https://github.com/pbcquoc/vietocr ~/.cache/vi-dfd/vietocr
  git -C ~/.cache/vi-dfd/vietocr checkout fe8c3a7fc714aec57ab81cec844eb3adf0c1636c
  ```
  Pretrained `vgg_seq2seq.pth` is downloaded automatically from `https://vocr.vn/data/vietocr/vgg_seq2seq.pth` and verified against SHA-256 `0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db` (see [docs/BASELINES.md](docs/BASELINES.md)).
- **Trained checkpoints & ONNX exports:** Not committed to Git (about 3 GB). [CHECKPOINTS.md](CHECKPOINTS.md) lists the Google Drive link, run ID and file name of every checkpoint reported in the paper (teacher, CRNN, VietOCR, all E2/E3/E5 students) and of the ONNX FP32/INT8 exports. To reproduce from scratch, train the teacher first, then student runs under `configs/runs/E2/`–`E5/`.

### 2. Core training, evaluation, and ONNX commands

```bash
# Train teacher (E1) or student (E2/E3/E5)
python train.py --config configs/runs/E1/teacher_s42.yaml --data-root <DATA_ROOT>
python train.py --config configs/runs/E2/ti_dfd_s42.yaml --data-root <DATA_ROOT> --teacher-checkpoint <TEACHER_CKPT>

# Evaluate checkpoint or pre-decoded CSV predictions with shared Decision 4 metrics
python eval.py --config configs/runs/E2/ti_dfd_s42.yaml --checkpoint <BEST_CKPT> \
  --data-root <DATA_ROOT>/lmdb --subset-dir <DATA_ROOT>/splits/subsets

# Export ONNX (FP32 opset 17), quantize dynamic INT8, benchmark CPU latency (batch 1, 4 threads)
python bench/export_onnx.py --checkpoint <BEST_CKPT> --output <OUT>/ti_dfd_s42_fp32.onnx --verify-data <DATA_ROOT>/lmdb/val
python bench/quantize.py --input <OUT>/ti_dfd_s42_fp32.onnx --output <OUT>/ti_dfd_s42_int8.onnx
python bench/latency.py --model <OUT>/ti_dfd_s42_int8.onnx --output <OUT>/ti_dfd_s42_int8_dynamic_latency.json
```

### Re-creating the E2/E3 tables from the run records

Every run folder (`resolved.yaml`, `metadata.json`, `environment.txt`, `data_identity.json`, per-epoch `validation.csv`, final `metrics.csv`, logs) stores the commit hash, config hash, seed, GPU and data fingerprints. Given those folders under `results/runs/`, the E2/E3 tables and paired verdicts of the paper are rebuilt with:

```bash
python scripts/summarize_results.py --runs results/runs --out results/summary
```

The committed output is `results/summary/summary.md` (with `runs_used.csv`). E4, E5 and E7 analyses use `scripts/analyze_e4.py`, `scripts/analyze_e5.py` and `scripts/analyze_e7.py` (guides in `docs/`).

### 3. Running the CPU demo (FastAPI + Docker)

The serving layer (`serve/app.py`) uses **ONNX Runtime CPU only** (no PyTorch required) and automatically detects PARSeq, CRNN (CTC), or VietOCR (`vietocr_ar`) decoding from the sidecar `<model>.json` file.

**Option A — Run in Docker (recommended, reproducible CPU image):**

```bash
docker build -f serve/Dockerfile -t vi-dfd-serve .

# Mount your local folder containing <model>.onnx and <model>.json (read-only)
docker run --rm -p 8000:8000 \
  -v /path/to/onnx_artifacts:/models:ro \
  -e MODEL_PATH=/models/ti_dfd_s42_int8.onnx \
  -e OMP_NUM_THREADS=4 \
  vi-dfd-serve
```

**Option B — Run locally in `.venv`:**

```bash
python -m pip install -r serve/requirements.in
MODEL_PATH=/path/to/onnx_artifacts/ti_dfd_s42_int8.onnx uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

**Test the live API or open the browser UI (`http://localhost:8000/`):**

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/recognize -F "image=@/path/to/word_crop.png"
```

Example response:

```json
{
  "text": "tiếng",
  "confidence": 0.991421,
  "inference_ms": 8.412,
  "precision": "int8_dynamic",
  "decode_type": "parseq",
  "model": "ti_dfd_s42_int8.onnx"
}
```

## Data and dataset terms

Store datasets outside this repo and configure their paths. Do not commit VinText images, word crops, pretrained weights or checkpoints. Verify dataset terms before use; this README points users to the original source rather than redistributing data.

The vocabulary has **229 classes: 228 characters + EOS** (94 printable ASCII + 134 Vietnamese letters). Check it against the data with `python scripts/check_vocab_coverage.py <EDA_OUTPUT>/tables/04_character_vocabulary.csv` (the CSV is written by `notebooks/03_EDA.ipynb`).

## Attribution

- **PARSeq:** Bautista & Atienza (ECCV 2022), <https://github.com/baudm/parseq> — pinned at commit `1902db043c029a7e03a3818c616c06600af574be` (Apache-2.0; not vendored). Provides the ViT encoder, permutation language modeling decoder, and pretrained English PARSeq-S weights.
- **VietOCR:** Phạm Bảo Quốc, <https://github.com/pbcquoc/vietocr> — pinned at commit `fe8c3a7fc714aec57ab81cec844eb3adf0c1636c` (not vendored). Used as the E1 `vgg_seq2seq` Vietnamese STR baseline.
- **VinText dataset:** Nguyen et al. (CVPR 2021), *"Dictionary-guided Scene Text Recognition"* — source benchmark images and annotations (kept outside Git).
- **VietTDR:** Inherited factorized base/modifier/tone head concept; our implementation in `dfd/heads.py` is written from scratch to plug into PARSeq.
- **Knowledge Distillation & Structural KD:** Hinton et al. (2015) for standard temperature-scaled KL distillation; Structural KD for the marginal-distillation principle adapted here to Vietnamese diacritic decomposition (DFD).

Upstream code, pretrained checkpoints, and datasets retain their respective licenses and terms. See [THIRD_PARTY.md](THIRD_PARTY.md).
