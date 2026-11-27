#!/usr/bin/env bash
# 在已激活的 transformer 环境中执行；所有相对路径统一到项目根目录。
set -euo pipefail
cd "$(dirname "$0")/.."

python -c 'import torch; print("PyTorch:", torch.__version__); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"); assert torch.cuda.is_available(), "请先安装与服务器匹配的 CUDA 版 PyTorch"'

# 完成标记和参数一致的阶段会复用已有文件。
# PREPROCESS_WORKERS 控制 Moses 预处理的 CPU 进程数。
python -m transformer.data --workers "${PREPROCESS_WORKERS:-8}"
python train.py --config "${CONFIG:-configs/transformer-base.toml}" --device cuda "$@"
