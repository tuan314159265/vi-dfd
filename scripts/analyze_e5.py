"""Summarize frozen E5 evaluation results without training or GPU.

Usage:
    python scripts/analyze_e5.py --runs /path/to/runs --output results/e5

Run directories must contain resolved.yaml, metadata.json, metrics.csv and
eval_info.json.  The two winning E2 tuning trials are selected by the lock file.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

MODELS = ("ti_ce", "ti_factorized", "ti_kd", "ti_dfd")
SUBSETS = ("all", "diacritic_heavy", "small_crops", "rare_combinations")
SPLITS = ("test", "unseen_test")
METRICS = ("word_acc", "ned_score", "base_er", "modifier_er", "tone_er")
SEEDS = (42, 43, 44)


def write_csv(path: Path, records: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_candidate(folder: Path, winners: dict[str, str]):
    required = ("resolved.yaml", "metadata.json", "metrics.csv", "eval_info.json")
    if not all((folder / name).is_file() for name in required):
        return None
    config = yaml.safe_load((folder / "resolved.yaml").read_text(encoding="utf-8"))
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or metadata.get("smoke_test"):
        return None
    model, seed = config.get("variant"), config.get("seed")
    if model not in MODELS or seed not in SEEDS:
        return None
    experiment, stage = config.get("experiment"), config.get("stage")
    fraction = float((config.get("data") or {}).get("training_fraction", 1))
    if experiment == "E2" and fraction == 1:
        if stage == "tune" and folder.name != winners.get(model):
            return None
        if stage not in ("train", "tune"):
            return None
    elif experiment == "E5" and model in ("ti_ce", "ti_dfd") and seed == 42 and fraction in (.25, .5):
        if stage != "train":
            return None
    else:
        return None

    info = json.loads((folder / "eval_info.json").read_text(encoding="utf-8"))
    if info.get("precision") != "fp32":
        raise ValueError(f"{folder.name}: E5 requires fp32 evaluations")
    raw = list(csv.DictReader((folder / "metrics.csv").open(encoding="utf-8-sig", newline="")))
    expected = {(split, subset) for split in SPLITS for subset in SUBSETS}
    found = [r for r in raw if r["split"] in SPLITS and r["subset"] in SUBSETS and r["precision"] == "fp32"]
    pairs = [(r["split"], r["subset"]) for r in found]
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError(f"{folder.name}: missing or duplicated test/unseen subset rows")
    if not all(split in info.get("splits", {}) for split in SPLITS):
        raise ValueError(f"{folder.name}: eval_info.json does not confirm both splits")
    return model, int(seed), fraction, found, info


def analyze(runs: Path, output: Path, lock: Path):
    locked = json.loads(lock.read_text(encoding="utf-8"))
    winners = {"ti_kd": locked["kd"]["run_id"], "ti_dfd": locked["dfd"]["run_id"]}
    selected = {}
    for folder in sorted(runs.iterdir()):
        if not folder.is_dir():
            continue
        candidate = load_candidate(folder, winners)
        if candidate is None:
            continue
        model, seed, fraction, records, info = candidate
        key = (model, seed, fraction)
        if key in selected:
            raise ValueError(f"Duplicate E5 slot {key}: {selected[key][0]} and {folder.name}")
        selected[key] = (folder.name, records, info)

    expected = {(model, seed, 1.) for model in MODELS for seed in SEEDS}
    expected |= {(model, 42, fraction) for model in ("ti_ce", "ti_dfd") for fraction in (.25, .5)}
    if set(selected) != expected:
        raise ValueError(f"Missing slots: {sorted(expected - set(selected))}; unexpected: {sorted(set(selected) - expected)}")

    detailed, dataset_hashes = [], defaultdict(set)
    for (model, seed, fraction), (run_id, records, info) in selected.items():
        for split in SPLITS:
            fingerprint = info["splits"][split].get("lmdb_sha256")
            if not fingerprint:
                raise ValueError(f"{run_id}: missing {split} LMDB hash")
            dataset_hashes[split].add(fingerprint)
        for row in records:
            detailed.append({"run_id": run_id, "model": model, "seed": seed, "train_fraction": fraction,
                             "split": row["split"], "subset": row["subset"], "num_words": int(row["num_words"]),
                             **{metric: float(row[metric]) for metric in METRICS}})
    for split, fingerprints in dataset_hashes.items():
        if len(fingerprints) != 1:
            raise ValueError(f"Mismatch between {split} LMDB hashes across runs")

    grouped = defaultdict(list)
    for row in detailed:
        if row["train_fraction"] == 1:
            grouped[(row["model"], row["split"], row["subset"])].append(row)
    summary = []
    for (model, split, subset), records in sorted(grouped.items()):
        if sorted(r["seed"] for r in records) != list(SEEDS):
            raise ValueError(f"Bad seeds for {model}/{split}/{subset}")
        if len({r["num_words"] for r in records}) != 1:
            raise ValueError("Different sample counts across seeds")
        item = {"model": model, "split": split, "subset": subset, "n_seeds": 3,
                "num_words": records[0]["num_words"]}
        for metric in METRICS:
            values = [r[metric] for r in records]
            item[f"{metric}_mean"] = round(statistics.mean(values), 6)
            item[f"{metric}_sd"] = round(statistics.stdev(values), 6)
        summary.append(item)
    fraction_table = [r for r in detailed if r["model"] in ("ti_ce", "ti_dfd")
                      and r["seed"] == 42 and r["subset"] == "all"]
    fraction_table.sort(key=lambda r: (r["split"], r["train_fraction"], r["model"]))
    subset_table = [row for row in summary if row["subset"] != "all"]
    component_table = [{"model": row["model"], "split": row["split"], "subset": row["subset"],
                        "num_words": row["num_words"],
                        **{key: row[key] for metric in ("base_er", "modifier_er", "tone_er")
                           for key in (f"{metric}_mean", f"{metric}_sd")}}
                       for row in summary]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "e5_all_metrics.csv", detailed)
    write_csv(output / "e5_three_seed_summary.csv", summary)
    write_csv(output / "e5_data_fraction_seed42.csv", fraction_table)
    write_csv(output / "e5_subset_comparison.csv", subset_table)
    write_csv(output / "e5_component_errors.csv", component_table)
    (output / "e5_audit.json").write_text(json.dumps({
        "run_ids": {f"{model}/s{seed}/{fraction:g}": selected[(model, seed, fraction)][0]
                    for model, seed, fraction in sorted(selected)},
        "lmdb_sha256": {k: next(iter(v)) for k, v in dataset_hashes.items()},
        "note": "Hashes checked across runs, not against a local reference LMDB."
    }, indent=2) + "\n", encoding="utf-8")

    write_report(output / "E5_REPORT.md", summary, fraction_table, selected)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return selected
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, SPLITS):
        for model in ("ti_ce", "ti_dfd"):
            points = sorted((r for r in fraction_table if r["model"] == model and r["split"] == split),
                            key=lambda r: r["train_fraction"])
            ax.plot([100*r["train_fraction"] for r in points],
                    [100*r["word_acc"] for r in points], marker="o", label=model)
        ax.set_title(split)
        ax.set_xlabel("Training data (%)")
        ax.set_xticks((25, 50, 100))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Word accuracy (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "e5_data_fraction.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, subset in zip(axes, SUBSETS[1:]):
        labels = ["CE", "Factorized", "KD", "DFD"]
        for offset, split in ((-.18, "test"), (.18, "unseen_test")):
            vals = [100 * next(r["word_acc_mean"] for r in summary
                               if r["model"] == m and r["subset"] == subset and r["split"] == split)
                    for m in MODELS]
            ax.bar([i + offset for i in range(4)], vals, width=.34, label=split)
        ax.set_title(subset.replace("_", " "))
        ax.set_xticks(range(4), labels)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Mean word accuracy (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("VinText E5: Frozen difficult subsets (3 seeds)")
    fig.tight_layout()
    fig.savefig(output / "e5_subset_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, split in zip(axes, SPLITS):
        for metric in ("base_er", "modifier_er", "tone_er"):
            vals = [100 * next(r[f"{metric}_mean"] for r in summary
                               if r["model"] == m and r["split"] == split and r["subset"] == "all")
                    for m in MODELS]
            ax.plot(range(4), vals, marker="o", label=metric)
        ax.set_xticks(range(4), ["CE", "Factorized", "KD", "DFD"])
        ax.set_title(split)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Component error rate (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("VinText E5: Component error rates (3-seed mean, all words)")
    fig.tight_layout()
    fig.savefig(output / "e5_component_errors.png", dpi=180)
    plt.close(fig)
    return selected


def write_report(path: Path, summary: list[dict], fractions: list[dict], selected: dict):
    """Generate deterministic descriptive findings; no significance claims."""
    def row_for(model, split, subset="all"):
        return next(r for r in summary if (r["model"], r["split"], r["subset"]) == (model, split, subset))

    def percent(value):
        return f"{100 * value:.2f}"

    lines = ["# E5 — Phân tích tổng quát hóa VinText", "",
             "Báo cáo được tạo tự động từ 12 checkpoint E2 (3 seed/model) và 4 run E5 fraction (seed 42).",
             "Tất cả số liệu là FP32, không train hoặc đánh giá lại mô hình trong bước phân tích này.", "",
             "## 1. Kết quả toàn bộ tập đánh giá", "",
             "| Model | Test word acc (%), mean ± SD | Unseen test word acc (%), mean ± SD |",
             "|---|---:|---:|"]
    for model in MODELS:
        cells = []
        for split in SPLITS:
            rec = row_for(model, split)
            cells.append(f"{percent(rec['word_acc_mean'])} ± {percent(rec['word_acc_sd'])}")
        lines.append(f"| {model} | {cells[0]} | {cells[1]} |")
    lines += ["", "## 2. Các tập con khó (unseen_test)", "",
              "| Model | Subset | N (mỗi seed) | Word acc (%), mean ± SD | 1-NED, mean | Tone ER (%), mean |",
              "|---|---|---:|---:|---:|---:|"]
    for subset in SUBSETS[1:]:
        for model in MODELS:
            r = row_for(model, "unseen_test", subset)
            lines.append(f"| {model} | {subset} | {r['num_words']} | "
                         f"{percent(r['word_acc_mean'])} ± {percent(r['word_acc_sd'])} | "
                         f"{r['ned_score_mean']:.4f} | {percent(r['tone_er_mean'])} |")
    lines += ["", "## 3. Lỗi thành phần trên toàn bộ unseen_test", "",
              "| Model | Base ER (%) | Modifier ER (%) | Tone ER (%) |",
              "|---|---:|---:|---:|"]
    for model in MODELS:
        r = row_for(model, "unseen_test")
        lines.append(f"| {model} | {percent(r['base_er_mean'])} | "
                     f"{percent(r['modifier_er_mean'])} | {percent(r['tone_er_mean'])} |")
    lines += ["", "## 4. Hiệu quả dữ liệu (seed 42)", "",
              "| Train fraction | CE test (%) | DFD test (%) | DFD−CE (điểm %) | CE unseen (%) | DFD unseen (%) | DFD−CE (điểm %) |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for fraction in (.25, .5, 1.):
        vals = {}
        for split in SPLITS:
            for model in ("ti_ce", "ti_dfd"):
                vals[split, model] = next(r["word_acc"] for r in fractions if
                                          r["train_fraction"] == fraction and r["model"] == model and r["split"] == split)
        lines.append(f"| {fraction*100:.0f}% | {percent(vals['test','ti_ce'])} | "
                     f"{percent(vals['test','ti_dfd'])} | {100*(vals['test','ti_dfd']-vals['test','ti_ce']):+.2f} | "
                     f"{percent(vals['unseen_test','ti_ce'])} | {percent(vals['unseen_test','ti_dfd'])} | "
                     f"{100*(vals['unseen_test','ti_dfd']-vals['unseen_test','ti_ce']):+.2f} |")
    dfd = row_for("ti_dfd", "unseen_test")
    ce = row_for("ti_ce", "unseen_test")
    lines += ["", "## 5. Diễn giải thận trọng", "",
              f"- Trên unseen_test/all, DFD đạt {percent(dfd['word_acc_mean'])}% và CE đạt "
              f"{percent(ce['word_acc_mean'])}% (trung bình 3 seed). "
              "Đây là chênh lệch mô tả, chưa phải kết luận thống kê.",
              "- Các run 25%/50% chỉ có **seed 42**; không có SD giữa seed cho thí nghiệm ít dữ liệu.",
              "- Rare combinations có rất ít mẫu (24 trên test, 33 trên unseen_test); tránh kết luận rộng từ tỷ lệ của subset này.",
              "- Component ER được tính trên các vị trí ký tự đã căn chỉnh; insertion/deletion được thống kê riêng ở pipeline eval.",
              "- Mean ± SD là độ lệch chuẩn mẫu của **3 seed**, không phải bootstrap CI.",
              "- Có thể có tập con chồng lấp; không cộng các số lượng subset để suy ra số mẫu của split.",
              "- Chưa đánh giá trên VnSceneText độc lập nếu chưa được cấp dataset.",
              "- Script kiểm tra các hash test/unseen LMDB nhất quán **giữa các run**, chưa đối chiếu trực tiếp với dataset gốc.",
              "- Trước khi nộp báo cáo, đối chiếu checkpoint/provenance và cấu hình training subset với protocol đã đóng băng.",
              "", "## 6. Artifact", "",
              "- `e5_all_metrics.csv`: từng metric theo run_id/seed/split/subset.",
              "- `e5_three_seed_summary.csv`: mean ± SD của 3 seed.",
              "- `e5_subset_comparison.csv`, `e5_component_errors.csv`: bảng chuyên đề.",
              "- `e5_data_fraction_seed42.csv`: CE vs DFD ở 25/50/100%.",
              "- `e5_audit.json`: danh sách 16 run đã chọn và fingerprint LMDB.",
              "- `e5_*.png`: các biểu đồ (khi có matplotlib).", "",
              f"Đã chọn {len(selected)} run. Báo cáo này có thể tái tạo bằng `scripts/analyze_e5.py`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/e5"))
    parser.add_argument("--lock", type=Path, default=Path(__file__).resolve().parents[1] / "configs/locked_hyperparameters.json")
    args = parser.parse_args()
    try:
        selected = analyze(args.runs, args.output, args.lock)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"E5 complete: {len(selected)} run slots -> {args.output}")


if __name__ == "__main__":
    main()
