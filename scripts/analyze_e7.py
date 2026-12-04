"""Reproducible E7 validation-error selection and cross-model comparison.

No model inference or training occurs. Expected input per run:
  <runs>/<run_id>/predictions/validation.csv
with source_id,label,prediction,raw_prediction,correct.

Select 20 mistakes per model by ascending SHA-256(seed + source_id), stable
independently of CSV row order. The output includes a manual-review template;
visual causes must not be inferred automatically from text differences.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


DEFAULT_RUNS = {
    "ti_ce": "20261119T040944Z_ti_ce_s42_09b547de",
    "ti_factorized": "20261119T063924Z_ti_factorized_s42_51534591",
    "ti_kd": "20261117T194943Z_ti_kd_s42_84e95e78",
    "ti_dfd": "20261119T135316Z_ti_dfd_s42_e9f45665",
}
REQUIRED = {"source_id", "label", "prediction", "raw_prediction", "correct"}
ERROR_CATEGORIES = "tone,modifier,base,insert_delete,punctuation,blur,small_text,occlusion,other"


def load_predictions(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation predictions: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not REQUIRED <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {sorted(REQUIRED)}")
        rows = {}
        for row in reader:
            key = row["source_id"].strip()
            if not key or key in rows:
                raise ValueError(f"{path}: empty/duplicate source_id {key!r}")
            if row["correct"] not in ("0", "1"):
                raise ValueError(f"{path}: correct must be 0/1 for {key}")
            # Preserve evaluator's explicit correctness semantics for invalid labels.
            if row["correct"] == "1" and row["label"] != row["prediction"]:
                raise ValueError(f"{path}: inconsistent correct=1 for {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"Empty predictions: {path}")
    return rows


def select_errors(rows: dict[str, dict[str, str]], count: int = 20, seed: int = 42) -> list[str]:
    wrong = [key for key, row in rows.items() if row["correct"] == "0"]
    wrong.sort(key=lambda key: (hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), key))
    return wrong[:count]


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze(runs_root: Path, output: Path, run_ids: dict[str, str] | None = None, count: int = 20) -> dict:
    if count <= 0:
        raise ValueError("count must be positive")
    run_ids = run_ids or DEFAULT_RUNS
    expected_models = set(DEFAULT_RUNS)
    if set(run_ids) != expected_models:
        raise ValueError(f"Expected models: {sorted(expected_models)}")

    # Validate all inputs before creating any output.
    models = {
        model: load_predictions(runs_root / run_id / "predictions" / "validation.csv")
        for model, run_id in run_ids.items()
    }
    ids = set(next(iter(models.values())))
    for model, rows in models.items():
        if set(rows) != ids:
            raise ValueError(f"{model}: source_id set differs from other models")
    for key in ids:
        labels = {rows[key]["label"] for rows in models.values()}
        if len(labels) != 1:
            raise ValueError(f"GT label mismatch at source_id={key}")

    output.mkdir(parents=True, exist_ok=True)
    selected, comparisons, summary = [], [], []
    for model, rows in models.items():
        chosen = select_errors(rows, count=count)
        for rank, key in enumerate(chosen, 1):
            selected.append({
                "model": model, "run_id": run_ids[model], "rank": rank,
                "source_id": key, "ground_truth": rows[key]["label"],
                "prediction": rows[key]["prediction"],
                "raw_prediction": rows[key]["raw_prediction"],
                "manual_category": "", "visual_cause": "", "notes": "",
            })
        summary.append({"model": model, "run_id": run_ids[model],
                        "validation_samples": len(rows),
                        "validation_errors": sum(r["correct"] == "0" for r in rows.values()),
                        "selected_errors": len(chosen)})

    # Shared comparisons encompass the union of the 20 selected errors/model.
    selected_ids = sorted({row["source_id"] for row in selected})
    for key in selected_ids:
        record = {"source_id": key, "ground_truth": models["ti_ce"][key]["label"]}
        for model, rows in models.items():
            record[f"{model}_prediction"] = rows[key]["prediction"]
            record[f"{model}_correct"] = rows[key]["correct"]
        record["ce_wrong_dfd_right"] = int(record["ti_ce_correct"] == "0" and record["ti_dfd_correct"] == "1")
        record["ce_right_dfd_wrong"] = int(record["ti_ce_correct"] == "1" and record["ti_dfd_correct"] == "0")
        comparisons.append(record)

    write_csv(output / "e7_selected_errors.csv",
              ["model", "run_id", "rank", "source_id", "ground_truth", "prediction",
               "raw_prediction", "manual_category", "visual_cause", "notes"], selected)
    write_csv(output / "e7_model_comparison.csv", list(comparisons[0]) if comparisons else
              ["source_id", "ground_truth"], comparisons)
    write_csv(output / "e7_summary.csv",
              ["model", "run_id", "validation_samples", "validation_errors", "selected_errors"], summary)
    audit = {"selection": "SHA256('42:'+source_id), ascending, first N errors per model",
             "scope": "validation only", "count_per_model": count,
             "run_ids": run_ids, "shared_validation_samples": len(ids),
             "selected_rows": len(selected), "unique_selected_source_ids": len(selected_ids)}
    (output / "e7_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "E7_REVIEW_GUIDE.md").write_text(
        "# E7 — Manual error analysis\n\n"
        "1. Verify e7_audit.json and four run IDs.\n"
        "2. Review `e7_selected_errors.csv`: 20 validation errors per model; same source_id can recur.\n"
        "3. Inspect **actual crops** from LMDB `val` using source-id; text alone cannot prove blur/occlusion.\n"
        "4. Fill manual_category (e.g. " + ERROR_CATEGORIES + ") and visual_cause/notes.\n"
        "5. Use `e7_model_comparison.csv` to contrast CE and DFD on the **same source_id**.\n"
        "6. Summarize manual categories and illustrate representative crops with GT + predictions.\n\n"
        "**Caution:** selected errors are a reproducible sample for qualitative review, "
        "not a statistically representative error-rate estimate. Do not calculate overall "
        "accuracy from the selected mistakes.\n", encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(analyze(args.runs, args.output, count=args.count), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
