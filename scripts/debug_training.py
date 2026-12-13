"""本机单步调试入口：小样本数据准备、模型初始化和一次完整参数更新。

运行方法：
    python scripts/debug_training.py
    python scripts/debug_training.py --prepare-only

VS Code：运行和调试面板选择“Transformer：单步训练一轮”，按 F5。
数据沿用本机已有的 WMT14 Arrow 缓存，小样本产物保存到 data/wmt14-debug。
"""

import argparse
from datetime import datetime

from transformer.config import load_config, project_path
from transformer.data import (
    DEFAULT_CACHE_DIR,
    HFDataset,
    SPLITS,
    apply_bpe_and_build_vocab,
    prepare_encoded_data,
    train_joint_bpe,
    write_tokenized_parallel_data,
)
from transformer.training import run_training


def prepare_debug_data(directory, force=False):
    """从本机原始缓存中取 16 对训练、4 对验证、4 对测试样本。

    调用项目原有的预处理、BPE 和编码函数。
    首次运行会创建小样本词表；随后可以直接进入模型训练。
    """
    if (directory / "prepared.json").exists() and not force:
        print(f"复用本机调试数据：{directory}", flush=True)
        return

    # Hugging Face 已经把原始语料保存成可直接读取的 Arrow 文件。
    # 找到英德配置的缓存目录，直接读取这些本地文件。
    cache = DEFAULT_CACHE_DIR / "datasets" / "wmt___wmt14" / "de-en"
    candidates = list(cache.rglob("wmt14-train*.arrow"))
    if not candidates:
        raise FileNotFoundError(
            f"请先准备本机 WMT14 英德原始缓存，查找目录：{cache}"
        )
    cache = max(candidates, key=lambda path: path.stat().st_mtime).parent
    limits = {"train": 16, "validation": 4, "test": 4}

    for split in SPLITS:
        files = sorted(cache.glob(f"wmt14-{split}*.arrow"))
        if not files:
            raise FileNotFoundError(f"缓存缺少 {split} 划分：{cache}")
        dataset = HFDataset.from_file(str(files[0]))
        dataset = dataset.select(range(min(limits[split], len(dataset))))
        write_tokenized_parallel_data(
            dataset, directory / "tokenized", split, workers=1, force=force,
        )

    # 调试用 BPE 也只学习小样本，方便查看每个阶段的输入输出。
    train_joint_bpe(directory, merges=200, force=force)
    apply_bpe_and_build_vocab(directory, vocab_size=1000, force=force)
    prepare_encoded_data(directory, max_train_length=128, force=force)


def main():
    parser = argparse.ArgumentParser(description="本机单步学习 Transformer 训练流程")
    parser.add_argument("--prepare-only", action="store_true", help="只准备小样本数据")
    parser.add_argument("--rebuild-data", action="store_true", help="重新生成调试数据")
    parser.add_argument("--break-at-start", action="store_true", help="训练入口前暂停，供调试器使用")
    args = parser.parse_args()

    config = load_config("configs/transformer-debug.toml")
    prepare_debug_data(project_path(config["data"]["directory"]), force=args.rebuild_data)
    if args.prepare_only:
        return

    # 每次调试保存到独立目录，便于反复按 F5 观察初始化与参数更新。
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    config["training"]["output_dir"] += f"/{timestamp}"
    print(f"本次调试输出：{config['training']['output_dir']}", flush=True)

    # 在 VS Code 中暂停后，按 F11 进入 run_training 查看初始化。
    # 也可以在 training.py 的 logits、backward、optimizer 更新处设断点。
    if args.break_at_start:
        breakpoint()
    run_training(config)


if __name__ == "__main__":
    main()
