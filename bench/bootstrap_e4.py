"""Paired word-level bootstrap 95% CIs for FP32 vs dynamic INT8 (Decision 4).

Protocol (docs/EXPERIMENTS.md, Decision 4):
- 1,000 resamples with replacement over words of the split (default: test), seed 42.
- FP32 and dynamic INT8 of the same checkpoint share the exact same resampled word
  indices in each iteration (paired bootstrap).
- Relative ER change = (ER_int8 - ER_fp32) / ER_fp32 for base_er, modifier_er, tone_er,
  computed using micro ratios (sum of errors / sum of normalized GT characters) per resample.
- Reports 95% percentile CIs ([2.5%, 97.5%]), plus absolute ER delta (pp) and word_acc delta (pp).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dfd.metrics import (  # noqa: E402
    component_error_counts,
    contains_invalid_character,
    normalize_text,
)

DEFAULT_MODELS = [
    "teacher_s42",
    "ti_ce_s42",
    "ti_ce_s43",
    "ti_ce_s44",
    "ti_factorized_s42",
    "ti_factorized_s43",
    "ti_factorized_s44",
    "ti_kd_s42",
    "ti_kd_s43",
    "ti_kd_s44",
    "ti_dfd_s42",
    "ti_dfd_s43",
    "ti_dfd_s44",
    "crnn_s42",
    "vietocr_s42",
]

COMPONENTS = ("base", "modifier", "tone")


def load_predictions_csv(path: Path) -> dict[str, str]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"source_id", "prediction"}.issubset(reader.fieldnames):
            raise ValueError(f"Expected source_id,prediction columns in {path}")
        preds: dict[str, str] = {}
        for row in reader:
            sid = row["source_id"]
            if sid in preds:
                raise ValueError(f"Duplicate source_id {sid!r} in {path}")
            preds[sid] = row["prediction"]
    return preds


def _per_word_arrays(predictions: list[str], ground_truths: list[str]) -> dict[str, np.ndarray]:
    if len(predictions) != len(ground_truths) or not ground_truths:
        raise ValueError("Predictions and ground truths must be non-empty and equal length")
    n = len(ground_truths)
    arrays = {
        "base": np.empty(n, dtype=np.int64),
        "modifier": np.empty(n, dtype=np.int64),
        "tone": np.empty(n, dtype=np.int64),
        "total": np.empty(n, dtype=np.int64),
        "correct": np.empty(n, dtype=np.int64),
    }
    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        counts = component_error_counts(pred, gt)
        arrays["base"][i] = counts["base_errors"]
        arrays["modifier"][i] = counts["modifier_errors"]
        arrays["tone"][i] = counts["tone_errors"]
        arrays["total"][i] = counts["total"]
        p_norm, g_norm = normalize_text(pred), normalize_text(gt)
        arrays["correct"][i] = int(
            not (contains_invalid_character(p_norm) or contains_invalid_character(g_norm))
            and p_norm == g_norm
        )
    return arrays


def paired_bootstrap_fp32_vs_int8(
    fp32_predictions: list[str],
    int8_predictions: list[str],
    ground_truths: list[str],
    *,
    resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute paired word-level bootstrap 95% percentile CIs for FP32 vs INT8."""
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    fp32 = _per_word_arrays(fp32_predictions, ground_truths)
    int8 = _per_word_arrays(int8_predictions, ground_truths)
    n = len(ground_truths)
    if not np.array_equal(fp32["total"], int8["total"]):
        raise RuntimeError("Ground-truth character denominator mismatch between FP32 and INT8")

    denom_total = int(fp32["total"].sum())
    if denom_total == 0:
        raise ValueError("Ground truths contain zero characters")

    rng = np.random.default_rng(seed)
    # Chunk index generation to keep peak memory modest even for large N.
    chunk_size = 200
    boot_rel = {c: np.empty(resamples, dtype=np.float64) for c in COMPONENTS}
    boot_abs = {c: np.empty(resamples, dtype=np.float64) for c in COMPONENTS}
    boot_wa_delta = np.empty(resamples, dtype=np.float64)

    for start in range(0, resamples, chunk_size):
        end = min(start + chunk_size, resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        den = fp32["total"][idx].sum(axis=1).astype(np.float64)
        for c in COMPONENTS:
            er_fp32 = fp32[c][idx].sum(axis=1) / den
            er_int8 = int8[c][idx].sum(axis=1) / den
            boot_abs[c][start:end] = er_int8 - er_fp32
            with np.errstate(divide="ignore", invalid="ignore"):
                boot_rel[c][start:end] = np.where(er_fp32 > 0, (er_int8 - er_fp32) / er_fp32, np.nan)
        boot_wa_delta[start:end] = (int8["correct"][idx].sum(axis=1) - fp32["correct"][idx].sum(axis=1)) / n

    result: dict = {
        "num_words": n,
        "num_gt_chars": denom_total,
        "resamples": resamples,
        "seed": seed,
    }
    for c in COMPONENTS:
        er32 = float(fp32[c].sum() / denom_total)
        er8 = float(int8[c].sum() / denom_total)
        rel_point = float((er8 - er32) / er32) if er32 > 0 else None
        finite_rel = boot_rel[c][np.isfinite(boot_rel[c])]
        rel_ci = [float(x) for x in np.percentile(finite_rel, [2.5, 97.5])] if finite_rel.size else None
        abs_ci = [float(x) for x in np.percentile(boot_abs[c], [2.5, 97.5])]
        result[f"{c}_er"] = {
            "fp32": er32,
            "int8": er8,
            "abs_delta": er8 - er32,
            "abs_delta_ci95": abs_ci,
            "rel_change": rel_point,
            "rel_change_ci95": rel_ci,
        }

    wa32 = float(fp32["correct"].mean())
    wa8 = float(int8["correct"].mean())
    result["word_acc"] = {
        "fp32": wa32,
        "int8": wa8,
        "delta": wa8 - wa32,
        "delta_ci95": [float(x) for x in np.percentile(boot_wa_delta, [2.5, 97.5])],
    }
    return result


def align_predictions(samples, preds: dict[str, str], label: str) -> list[str]:
    expected_ids = [s.source_id for s in samples]
    if set(expected_ids) != set(preds):
        missing = len(set(expected_ids) - set(preds))
        extra = len(set(preds) - set(expected_ids))
        raise ValueError(f"{label} source_id mismatch: missing={missing}, extra={extra}")
    return [preds[sid] for sid in expected_ids]


def format_markdown(records: list[dict], split: str, resamples: int, seed: int) -> str:
    lines = [
        f"# E4 Paired Word-Level Bootstrap (FP32 vs Dynamic INT8, `{split}`)",
        "",
        f"Decision 4 protocol: `{resamples}` word-level paired resamples, `seed={seed}`, 95% percentile CI.",
        "Relative ER change = `(ER_int8 - ER_fp32) / ER_fp32 × 100%` (positive = INT8 higher error; negative = INT8 lower error).",
        "",
        "| Checkpoint | Δ Word Acc (pp) [95% CI] | Base ER rel Δ (%) [95% CI] | Mod ER rel Δ (%) [95% CI] | Tone ER rel Δ (%) [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for rec in records:
        wa = rec["word_acc"]
        wa_s = f"{wa['delta']*100:+.2f} [{wa['delta_ci95'][0]*100:+.2f}, {wa['delta_ci95'][1]*100:+.2f}]"
        cols = []
        for c in COMPONENTS:
            m = rec[f"{c}_er"]
            if m["rel_change"] is None or m["rel_change_ci95"] is None:
                cols.append("N/A")
            else:
                cols.append(
                    f"{m['rel_change']*100:+.2f} [{m['rel_change_ci95'][0]*100:+.2f}, {m['rel_change_ci95'][1]*100:+.2f}]"
                )
        lines.append(f"| `{rec['checkpoint']}` | {wa_s} | {cols[0]} | {cols[1]} | {cols[2]} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, required=True, help="Directory with <model>_fp32_predictions and <model>_int8_dynamic_predictions")
    p.add_argument("--data-root", type=Path, required=True, help="Processed dataset root containing lmdb/")
    p.add_argument("--split", default="test", choices=["validation", "test", "unseen_test"])
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-md", type=Path, required=True)
    args = p.parse_args(argv)

    from dfd.evaluation import read_lmdb, split_dir

    samples = read_lmdb(args.data_root / "lmdb" / split_dir(args.split))
    ground_truths = [s.label for s in samples]

    records = []
    for model in args.models:
        fp32_csv = args.artifacts_dir / f"{model}_fp32_predictions" / f"{args.split}.csv"
        int8_csv = args.artifacts_dir / f"{model}_int8_dynamic_predictions" / f"{args.split}.csv"
        fp32_preds = align_predictions(samples, load_predictions_csv(fp32_csv), f"{model} fp32")
        int8_preds = align_predictions(samples, load_predictions_csv(int8_csv), f"{model} int8")
        stats = paired_bootstrap_fp32_vs_int8(
            fp32_preds,
            int8_preds,
            ground_truths,
            resamples=args.resamples,
            seed=args.seed,
        )
        records.append({"checkpoint": model, "split": args.split, **stats})

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(records, args.split, args.resamples, args.seed)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
