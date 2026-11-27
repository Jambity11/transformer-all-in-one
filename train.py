"""服务器训练入口：读取配置，覆盖命令行参数，启动或恢复训练。"""

import argparse

from transformer.config import load_config
from transformer.training import run_training


def main():
    parser = argparse.ArgumentParser(description="训练手写 Transformer")
    parser.add_argument("--config", default="configs/transformer-base.toml")
    parser.add_argument("--data-dir", help="覆盖配置中的已编码数据目录")
    parser.add_argument("--output-dir", help="覆盖配置中的实验输出目录")
    parser.add_argument("--device", help="例如 cuda、cuda:1 或 cpu")
    parser.add_argument("--precision", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--tokens-per-batch", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resume", nargs="?", const="auto", help="auto 使用输出目录中的 latest.pt，也可指定路径")
    parser.add_argument("--swanlab", action="store_true", help="启用 SwanLab 云端训练监控")
    parser.add_argument("--swanlab-mode", choices=("online", "offline", "disabled"))
    args = parser.parse_args()

    config = load_config(args.config)
    if args.data_dir:
        config["data"]["directory"] = args.data_dir
    for key in ("output_dir", "device", "precision", "max_steps", "tokens_per_batch", "accumulation_steps", "num_workers"):
        value = getattr(args, key)
        if value is not None:
            config["training"][key] = value
    if args.swanlab or args.swanlab_mode:
        config.setdefault("tracking", {})["mode"] = args.swanlab_mode or "online"
    run_training(config, resume=args.resume)


if __name__ == "__main__":
    main()
