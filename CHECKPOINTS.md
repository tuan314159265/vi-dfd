# Trained checkpoints

Checkpoints are too large for Git (about 3 GB in total), so they are kept in Google Drive.
Every checkpoint below is the **best-validation checkpoint** of one run that is reported in
the paper. Each run ID is the folder name under `results/runs/` (light run records: configs,
metrics, logs; no checkpoints or predictions) and is recorded in the checkpoint's run metadata.
The teacher's own records are in `docs/e1/` (see the note below the table). Access is restricted to course evaluation;
ask the authors if a link does not open.

**Submission folder:** <https://drive.google.com/drive/folders/1EmpBr6d3NwRvl4u4kAk9NWl6VU4OkYpx>

## Teacher, baselines and ONNX exports

| Model | File | Run ID | Val. word acc. | Link |
|---|---|---|---:|---|
| PARSeq-S teacher (E1) | `teacher/teacher_parseq_s_s42.ckpt` | `20261109T104440Z_teacher_s42_e478bc06` (training, seed 42) | 88.67 | [file](https://drive.google.com/file/d/1dheUom2n4eXOUJOrpHNjJ182biQ6kiUf/view) |
| CRNN (E1) | `E1_baselines/crnn_s42.pt` | `20261122T204604Z_crnn_s42_3daf107c` | 63.30 | [file](https://drive.google.com/file/d/1ly3IvzIsBJde0i8Nf10eGoEFl8CfCfVd/view) |
| VietOCR vgg_seq2seq (E1) | `E1_baselines/vietocr_s42.pt` | `20261122T205156Z_vietocr_s42_b0682572` | 84.60 | [file](https://drive.google.com/file/d/1yLHAOGI_9kp_2T0-KtqDFXFavnytwBT1/view) |
| FP32 + dynamic INT8 ONNX graphs of all models (E4, E6) | `onnx_E4_E6/onnx_models.zip` | exported from the checkpoints in this file | – | [file](https://drive.google.com/file/d/1NF5liYcqh3VUHEC3dIXPryMFr-ySg_3o/view) |

Teacher numbers: 88.67 is the validation accuracy logged during training (AMP). The paper's
E1 row (validation 88.71, test 84.60, unseen_test 87.79) comes from the FP32 re-score of the same
checkpoint, recorded in `docs/e1/teacher_s42_rescore_20261130/` (run `20261130T152315Z_teacher_s42_1887a4b1`).
The teacher training record is summarised in `docs/e1/teacher_s42_summary.csv`.

## E2: main student comparison (three seeds)

| Model | Seed | File | Run ID | Link |
|---|---:|---|---|---|
| Ti-CE | 42 | `E2_main_students/ti_ce_s42.ckpt` | `20261119T040944Z_ti_ce_s42_09b547de` | [file](https://drive.google.com/file/d/12kLg71ibPkB2zUoSCdluBvzGjKs-55k3/view) |
| Ti-CE | 43 | `E2_main_students/ti_ce_s43.ckpt` | `20261119T055922Z_ti_ce_s43_10540ebb` | [file](https://drive.google.com/file/d/1N6YRXkNEZupIugCen26KuE9wSBEujF7B/view) |
| Ti-CE | 44 | `E2_main_students/ti_ce_s44.ckpt` | `20261119T060454Z_ti_ce_s44_e4192a60` | [file](https://drive.google.com/file/d/1Hn95o2m83bajRNQPHPa3SGp7nd9WJ4PR/view) |
| Ti-KD | 42 | `E2_main_students/ti_kd_s42.ckpt` | `20261117T194943Z_ti_kd_s42_84e95e78` | [file](https://drive.google.com/file/d/1H5jKSHtyoU7BYnz-fcYkVSOD5WyTnWWM/view) |
| Ti-KD | 43 | `E2_main_students/ti_kd_s43.ckpt` | `20261123T093321Z_ti_kd_s43_3971b310` | [file](https://drive.google.com/file/d/1c9BfTbg1nIBt2zFlXcIOlcG4_k9-cnlV/view) |
| Ti-KD | 44 | `E2_main_students/ti_kd_s44.ckpt` | `20261123T100549Z_ti_kd_s44_71c76171` | [file](https://drive.google.com/file/d/1dxxPydqVOrIGzogt02hDKWQ6W9z595FH/view) |
| Ti-Fact | 42 | `E2_main_students/ti_factorized_s42.ckpt` | `20261119T063924Z_ti_factorized_s42_51534591` | [file](https://drive.google.com/file/d/16zU7n5RMeZ7_gBUSCbAB6hGuJuNppQOv/view) |
| Ti-Fact | 43 | `E2_main_students/ti_factorized_s43.ckpt` | `20261120T095439Z_ti_factorized_s43_26cb3a19` | [file](https://drive.google.com/file/d/1nNGTJ9cKF1dOiHcKw4TVgTK2Y5L82mcs/view) |
| Ti-Fact | 44 | `E2_main_students/ti_factorized_s44.ckpt` | `20261119T072220Z_ti_factorized_s44_5c391dad` | [file](https://drive.google.com/file/d/1cIYbBYCAM77xtoPw-xxyYApsGSALgkI_/view) |
| Ti-DFD | 42 | `E2_main_students/ti_dfd_s42.ckpt` | `20261119T135316Z_ti_dfd_s42_e9f45665` | [file](https://drive.google.com/file/d/1gtGyM2I5Dxk4e2mKKPa0TdzC4_agUYQU/view) |
| Ti-DFD | 43 | `E2_main_students/ti_dfd_s43.ckpt` | `20261123T044842Z_ti_dfd_s43_e10e48f5` | [file](https://drive.google.com/file/d/1DOGLsvCqe_BqEFj2YZMRUNzOaq_qd6AT/view) |
| Ti-DFD | 44 | `E2_main_students/ti_dfd_s44.ckpt` | `20261123T040349Z_ti_dfd_s44_f422c7ea` | [file](https://drive.google.com/file/d/1WY8AeoTvqHX31IlfIpzMzkFgduIjW8r8/view) |

## E3: ablations

The "− validity mask" row of the paper uses the Ti-DFD seed-42 checkpoint above, decoded
without the mask (run record `20261123T041142Z_no_validity_mask_s42_c1675cb6`). The
temperature sweep reuses tuning runs; τ = 1 is the Ti-DFD seed-42 checkpoint.

| Variant | Seed | File | Run ID | Link |
|---|---:|---|---|---|
| − tone weighting | 42 | `E3_ablations/no_tone_weight_s42.ckpt` | `20261123T040305Z_no_tone_weight_s42_0b8fb320` | [file](https://drive.google.com/file/d/1oH4eWdwLPrEf0vGrkAftNHKYcNKury2U/view) |
| − tone weighting | 43 | `E3_ablations/no_tone_weight_s43.ckpt` | `20261123T053441Z_no_tone_weight_s43_14a9545a` | [file](https://drive.google.com/file/d/18M4DHM7LeP8oxjiphCEtOI0KZ8afvfnS/view) |
| − tone weighting | 44 | `E3_ablations/no_tone_weight_s44.ckpt` | `20261123T045048Z_no_tone_weight_s44_4eb12392` | [file](https://drive.google.com/file/d/15IS_trPsjGBD8nru2tP9ozZ6vhTLgh5D/view) |
| Joint KD on factorized head | 42 | `E3_ablations/joint_kd_s42.ckpt` | `20261123T103930Z_joint_kd_s42_ac974450` | [file](https://drive.google.com/file/d/1Z1lObiAG7kKUWKRDVnFI4MWBH10R9-Ic/view) |
| Joint KD on factorized head | 43 | `E3_ablations/joint_kd_s43.ckpt` | `20261123T111632Z_joint_kd_s43_1d02f360` | [file](https://drive.google.com/file/d/14VHy8LIefeCgJZD4KCEfwY8xg-UaWBar/view) |
| Joint KD on factorized head | 44 | `E3_ablations/joint_kd_s44.ckpt` | `20261123T115518Z_joint_kd_s44_032c8759` | [file](https://drive.google.com/file/d/1zbPk4Wt-mb3cD0QE15LvNrKU8mqL93jP/view) |
| Marginal + joint KD | 42 | `E3_ablations/marginal_joint_kd_s42.ckpt` | `20261123T122254Z_marginal_joint_kd_s42_185f0a9c` | [file](https://drive.google.com/file/d/1SMCkA6kpc4vZ6MT6EB0zVWjO0SiQ2IeU/view) |
| Tone-only KD | 42 | `E3_ablations/tone_only_kd_s42.ckpt` | `20261123T053758Z_tone_only_kd_s42_99fe2fd6` | [file](https://drive.google.com/file/d/1kH1CoKbTAZTiJ8rJ8AJiEbIqxaEqgyOF/view) |
| Temperature τ = 2 | 42 | `E3_ablations/temperature_sweep_s42_tau2.ckpt` | `20261119T143950Z_ti_dfd_s42_617dd01e` | [file](https://drive.google.com/file/d/1T2m13p3nu9iHLPmUrweaXhiGYXGJL8_O/view) |
| Temperature τ = 4 | 42 | `E3_ablations/temperature_sweep_s42_tau4.ckpt` | `20261119T144305Z_ti_dfd_s42_00966839` | [file](https://drive.google.com/file/d/1Mjxz2QhY1M9Wmll4ter2R_VdPrpTMTgn/view) |

## E5: reduced training data (seed 42)

| Model | Fraction | File | Run ID | Link |
|---|---:|---|---|---|
| Ti-CE | 25% | `E5_low_data/ti_ce_s42_fraction25.ckpt` | `20261123T163733Z_ti_ce_s42_2a45bac2` | [file](https://drive.google.com/file/d/1bUanHaA2NwiS_UA2gP35ebCwihx4Nhl4/view) |
| Ti-CE | 50% | `E5_low_data/ti_ce_s42_fraction50.ckpt` | `20261123T165040Z_ti_ce_s42_d80e1c3b` | [file](https://drive.google.com/file/d/1Z2GD0t15f0mARJxsLLljaRYjYJoCSKNC/view) |
| Ti-DFD | 25% | `E5_low_data/ti_dfd_s42_fraction25.ckpt` | `20261123T171236Z_ti_dfd_s42_e48a9b74` | [file](https://drive.google.com/file/d/1XS7ElaISACtWgkcs2NrDtprolxdbHIeh/view) |
| Ti-DFD | 50% | `E5_low_data/ti_dfd_s42_fraction50.ckpt` | `20261123T172828Z_ti_dfd_s42_87bd678b` | [file](https://drive.google.com/file/d/1GjmbU0f3VUod8Lec_bPr36fkYDg8kOv6/view) |
| Ti-KD | 25% | `E5_low_data/ti_kd_s42_fraction25.ckpt` | `20261206T120631Z_ti_kd_s42_7579c2ff` | [file](https://drive.google.com/file/d/1pnMdl-7Ql2jMGolwEoTcLRFVSBNOhlyt/view) |
| Ti-Fact | 25% | `E5_low_data/ti_factorized_s42_fraction25.ckpt` | `20261206T115308Z_ti_factorized_s42_c3f4f860` | [file](https://drive.google.com/file/d/18jl4i___st5FAmvABP4PpimvavOObKsN/view) |

## Using a checkpoint

Prerequisites: the pinned PARSeq checkout (`PARSEQ_ROOT`, see the README), the dependencies of
`requirements*.txt`, and the VinText LMDBs and splits rebuilt from the original dataset
(`<DATA_ROOT>/lmdb`, `<DATA_ROOT>/splits`; README, "Data").

```bash
# PARSeq teacher / students (Lightning .ckpt): re-score on the frozen splits.
# eval.py creates a new run folder under results/runs/ and needs a clean Git working tree.
python eval.py --config configs/runs/E2/ti_dfd_s42.yaml --checkpoint <path>/ti_dfd_s42.ckpt   --data-root <DATA_ROOT>/lmdb --subset-dir <DATA_ROOT>/splits/subsets   --splits validation test unseen_test

# Export to ONNX and quantize (E4/E6)
python bench/export_onnx.py --checkpoint <path>/ti_dfd_s42.ckpt --output ti_dfd_s42_fp32.onnx --verify-data <DATA_ROOT>/lmdb/val
python bench/quantize.py --input ti_dfd_s42_fp32.onnx --output ti_dfd_s42_int8.onnx
```

Use the config that matches the checkpoint (`configs/runs/E1`, `E2`, `E3`, `E5`; the file name
equals the checkpoint name). The scores in the paper are in each run's `metrics.csv` under
`results/runs/<run_id>/`; a re-score should match them up to hardware-level numerical noise.

The CRNN and VietOCR `.pt` files are not Lightning checkpoints. To re-score them, copy the run
folder `results/runs/<run_id>/`, put the `.pt` file in `<copy>/checkpoints/` with a name matching
`best-*.pt`, and run `python scripts/eval_baseline.py --run-dir <copy> --data-root <DATA_ROOT>/lmdb
--splits validation test unseen_test` (see [docs/BASELINES.md](docs/BASELINES.md)).
