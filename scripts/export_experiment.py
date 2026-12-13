"""归档轻量实验证据，并从原始日志生成 CSV 与三张训练曲线。

运行前安装：python -m pip install -e ".[report]"
默认读取本项目 Transformer Base 的已完成实验。检查点继续保存在 runs/。
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export(run_dir, evaluation_dir, output_dir):
    sources = {
        "config.json": run_dir / "config.json",
        "environment.json": run_dir / "environment.json",
        "training-metrics.jsonl": run_dir / "metrics.jsonl",
        "metrics.json": evaluation_dir / "metrics.json",
        "hypotheses.de": evaluation_dir / "hypotheses.de",
        "references.de": evaluation_dir / "references.de",
    }
    # SwanLab 附带硬件、Python 版本与启动命令；存在时一并保留原始记录。
    metadata = sorted(run_dir.glob("swanlog/*/files/swanlab-metadata.json"))
    if metadata:
        sources["swanlab-metadata.json"] = metadata[0]
    if (run_dir / "swanlab-run.json").is_file():
        sources["swanlab-run.json"] = run_dir / "swanlab-run.json"
    # 先检查原始材料齐全，再创建归档，方便定位缺失文件。
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    if run_dir == output_dir or evaluation_dir == output_dir:
        raise ValueError("输出目录应独立于原始实验目录")

    records = [json.loads(line) for line in sources["training-metrics.jsonl"].read_text(encoding="utf-8").splitlines() if line.strip()]
    train = sorted((row for row in records if "train_loss" in row), key=lambda row: row["step"])
    validation = sorted((row for row in records if "val_nll" in row), key=lambda row: row["step"])
    best = min(validation, key=lambda row: row["val_nll"])
    metrics = json.loads(sources["metrics.json"].read_text(encoding="utf-8"))
    for name in ("hypotheses.de", "references.de"):
        count = len(sources[name].read_text(encoding="utf-8").splitlines())
        if count != metrics["sentences"]:
            raise ValueError(f"{name}: {count} 行，与评分句子数不一致")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        shutil.copyfile(source, output_dir / name)

    # 同一步的训练、验证记录合并成一行；缺失的指标保留为空。
    columns = ["step", "epoch", "train_loss", "lr", "grad_norm", "target_tokens_per_update",
               "target_tokens_per_second", "val_nll", "val_ppl", "val_tokens"]
    merged = {}
    for row in records:
        merged.setdefault(row["step"], {}).update(row)
    with (output_dir / "training-curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for _, row in sorted(merged.items()))

    summary = {
        "completed_step": train[-1]["step"],
        "evaluation_step": metrics["step"],
        "training_records": len(train),
        "validation_records": len(validation),
        "best_validation": best,
        "final_training": train[-1],
        "final_validation": validation[-1],
    }
    write_json(output_dir / "summary.json", summary)
    config = json.loads(sources["config.json"].read_text(encoding="utf-8"))
    plot_curves(train, validation, best, config["training"]["warmup_steps"], output_dir / "figures")

    # 仅对原始证据记录校验值，便于确认下载和复制后的内容一致。
    checksums = {
        name: {"bytes": (output_dir / name).stat().st_size,
               "sha256": hashlib.sha256((output_dir / name).read_bytes()).hexdigest()}
        for name in sources
    }
    write_json(output_dir / "checksums.json", checksums)
    print(f"已归档：{output_dir}")
    print(f"训练 {len(train)} 条 / 验证 {len(validation)} 条 / 测试 {metrics['sentences']} 句")


def plot_curves(train, validation, best, warmup_steps, directory):
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "svg.fonttype": "none"})
    charts = [
        ("training-loss", train, "train_loss", "Training loss", "Label-smoothed cross-entropy", "#2563eb"),
        ("validation-nll", validation, "val_nll", "Validation NLL", "Negative log-likelihood", "#0f766e"),
        ("learning-rate", train, "lr", "Learning rate", "Learning rate", "#d97706"),
    ]
    for filename, rows, key, title, ylabel, color in charts:
        fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
        ax.plot([row["step"] for row in rows], [row[key] for row in rows], color=color, linewidth=1.7)
        ax.set(title=title, xlabel="Optimizer updates", ylabel=ylabel, xlim=(0, train[-1]["step"]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
        ax.grid(alpha=0.18)
        if key == "val_nll":
            ax.scatter([best["step"]], [best[key]], color=color, s=35, zorder=3)
            ax.annotate(f"Best: {best[key]:.4f} at {best['step']:,}", (best["step"], best[key]),
                        xytext=(-190, 45), textcoords="offset points",
                        arrowprops={"arrowstyle": "->", "color": color})
        if key == "lr":
            ax.axvline(warmup_steps, color="#64748b", linestyle="--", linewidth=1)
            ax.text(warmup_steps + train[-1]["step"] * 0.02, max(row[key] for row in rows) * 0.95,
                    f"Warmup: {warmup_steps:,} updates", color="#475569")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        fig.savefig(directory / f"{filename}.png", dpi=180)
        fig.savefig(directory / f"{filename}.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/transformer-base")
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/wmt14-en-de/transformer-base")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    evaluation_dir = (args.evaluation_dir or run_dir / "evaluation-test-step99000").resolve()
    export(run_dir, evaluation_dir, args.output_dir.resolve())


if __name__ == "__main__":
    main()
