# 单步走完一次训练

目标是跟踪一批文本从编号、掩码、模型计算、损失到参数更新的完整过程。项目提供独立的小样本入口，使用 CPU 和一次更新，适合逐行观察。

## 启动前

在项目根目录完成可编辑安装，并在 VS Code 中选择该 Python 环境。调试功能使用 Python 与 Python Debugger 扩展。

```bash
python -m pip install -e .
```

调试脚本从项目 `.cache/huggingface/datasets/` 中读取 WMT14 原始 Arrow 缓存。已有完整数据下载缓存时可直接运行；首次使用可以通过预览入口下载原始数据并查看样本：

```bash
python -m transformer.data --stage preview
```

此步骤会获取完整原始划分，下载量与完整数据准备相同。首次运行调试脚本会从缓存取前 16 对训练、4 对验证、4 对测试句子，学习小样本 BPE 并编码，结果写入 `data/wmt14-debug/`。长度过滤后的实际训练数以终端和元数据为准。

## 两种进入方式

**VS Code：**打开“运行和调试”，选择“Transformer：单步训练一轮”，按 F5。程序在 `run_training(config)` 前暂停，按 F11 进入训练函数。F10 执行当前行，F11 进入函数，Shift+F11 返回调用位置，F5 继续到下一个断点。

**终端：**使用 Python 自带的 pdb：

```bash
python scripts/debug_training.py --break-at-start
```

暂停后输入 `s` 进入函数、`n` 执行下一行、`p 变量名` 查看值、`c` 继续运行。希望先直接跑完一次，使用 `python scripts/debug_training.py`。

## 建议依次停在哪里

约定 `B` 为批大小，`S` 为源序列长度，`T` 为目标输入长度，`D` 为隐藏维度，`V` 为词表大小。

| 位置 | 观察内容 |
| --- | --- |
| `data.py`：`ParallelDataset.__getitem__` | 源、目标编号，BOS / EOS 的位置 |
| `data.py`：批次整理函数 | 补齐后的 `[B,S]` 和目标矩阵、PAD 位置 |
| `training.py`：构造目标输入与标签 | `tgt[:, :-1]` 与 `tgt[:, 1:]` 的错位关系 |
| `model.py`：`Seq2SeqTransformer.forward` | `[B,S]` / `[B,T]` 填充掩码、`[T,T]` 因果掩码 |
| `attention.py`：`MultiheadAttention.forward` | 投影、`view` / `transpose` 前后的 shape 和 stride |
| `functional.py`：计算 `score`、`weights`、`output` | 掩码广播、Softmax 维度、权重乘 V |
| `training.py`：计算 `logits` 与 `loss_sum` | `[B,T,V]` 预测、标签展平、PAD 忽略与平滑 |
| `training.py`：`backward()` 与优化器更新 | 参数梯度、裁剪、更新前后的参数值 |
| `training.py`：验证和保存 | 训练 / 评估模式切换、验证 NLL、检查点内容 |

VS Code 的监视窗口可以添加 `src.shape`、`tgt.shape`、`logits.shape`，具体变量名以暂停位置为准。观察 Dropout 时同时查看 `model.training`。

## 调试配置与产物

[transformer-debug.toml](../configs/transformer-debug.toml) 使用隐藏维度 64、4 个头、1 层 Encoder、1 层 Decoder、FFN 维度 128、CPU FP32，并在一次参数更新后验证和保存。调试数据和词表独立于 Base 实验。

每次启动将结果写入 `runs/debug/<时间戳>/`。单独准备或重新生成小样本数据可运行：

```bash
python scripts/debug_training.py --prepare-only
python scripts/debug_training.py --prepare-only --rebuild-data
```

相应 VS Code 配置在 [.vscode/launch.json](../.vscode/launch.json)，脚本在 [debug_training.py](../scripts/debug_training.py)。模型与张量的整体关系见 [架构说明](architecture.md)。
