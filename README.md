# transformer-all-in-one

从原理学习到完整实验的 PyTorch Transformer 项目：手写注意力、Encoder–Decoder 与训练循环，完成 WMT14 英语 → 德语翻译训练，并整理实现笔记、调试路径和汇报材料。

已在 **单张 RTX 4090** 上完成 **100,000 次参数更新**，测试集 **SacreBLEU 25.47 / chrF 56.34**。

## 实验结果

| 项目 | 本次实验 |
| --- | --- |
| 模型 | Transformer Base，6 层 Encoder + 6 层 Decoder |
| 参数量 | 62,840,424（约 62.84M） |
| 数据 | WMT14 `de-en`，英语 → 德语，测试 3,003 句 |
| 训练 | RTX 4090 24 GB，BF16，100,000 次更新 |
| 评估检查点 | 验证 NLL 最优的单个检查点，step 99,000 |
| 验证 NLL / PPL | 1.6206 / 5.0563 |
| 测试 SacreBLEU / chrF | **25.47 / 56.34** |
| 解码 | Beam size 4，length penalty 0.6，最多生成 256 个 token |

完整配置、环境、评分签名、日志和译文见 [实验报告](experiments/wmt14-en-de/transformer-base/README.md)；云端曲线见 [SwanLab 实验](https://swanlab.cn/@Jambity/transformer-all-in-one/runs/dd2027ab)。

原论文 Transformer Base 报告 WMT14 英德 BLEU **27.3**，两项报告值相差约 **1.83**。数据预处理、评分口径和检查点选择的对照见 [实验报告](experiments/wmt14-en-de/transformer-base/README.md#与原论文对照)。[论文来源](https://arxiv.org/html/1706.03762v7)

### 真实训练曲线

![训练损失](experiments/wmt14-en-de/transformer-base/figures/training-loss.png)

![验证 NLL](experiments/wmt14-en-de/transformer-base/figures/validation-nll.png)

![学习率](experiments/wmt14-en-de/transformer-base/figures/learning-rate.png)

图表直接来自原始日志。训练损失包含 0.1 标签平滑；验证 NLL 使用普通交叉熵。原始记录与可导入表格软件的 CSV 一并保存在实验目录。

### 翻译效果

**测试集第 2,096 句：**

> 英文：Is Europe's elite ready to do business with Britain?
>
> 模型：Ist Europas Elite bereit, mit Großbritannien Geschäfte zu machen?
>
> 参考：Ist Europas Elite bereit, mit Großbritannien Geschäfte zu machen?

**测试集第 1,612 句：原文复制现象。**

> 英文：This and another bedroom were completely burnt out.
>
> 模型：This and another bedroom were completely burnt out.
>
> 参考：Dieses und ein weiteres Zimmer brannten vollständig aus.

这些样例由人工选择，用于展示具体行为；整体质量由完整测试集指标衡量。更多案例见 [翻译案例分析](experiments/wmt14-en-de/transformer-base/examples.md)。

## 实现内容


- **模型**：缩放点积注意力、多头注意力、FFN、正弦位置编码、Post-LN Encoder–Decoder，以及两侧 Embedding 与输出投影的权重共享。
- **数据**：Moses 文本预处理、训练集英德共享 BPE、词表、磁盘编号索引、动态填充和按长度组批。
- **训练**：Teacher forcing、标签平滑、Adam 与 warmup 学习率、梯度累积、混合精度、验证、检查点恢复和可选 SwanLab 监控。
- **推理与评估**：单句翻译、束搜索、去 BPE / 去分词、SacreBLEU 与 chrF。
- **学习材料**：张量形状说明、源码阅读导航、单步调试、小样本训练和汇报 PPT。

模块组合方式见 [架构说明](docs/architecture.md)，分词与模型之间的接口见 [数据流水线](docs/data-pipeline.md)。

## 快速开始

### 1. 安装

在项目根目录执行，Python 版本要求为 3.11 及以上：

```bash
conda env create -f environment.yml
conda activate transformer
python -m pip install -e .
```

服务器已有合适的 Python / CUDA PyTorch 环境时，可直接执行最后一行。GPU 安装、文件传输、监控与训练恢复见 [服务器训练指南](docs/server-training.md)。本次实验的实际环境版本保存在 [environment.json](experiments/wmt14-en-de/transformer-base/environment.json)。

### 2. 准备数据并训练

```bash
python -m transformer.data --workers 8
python train.py --config configs/transformer-base.toml --device cuda
```

原始下载缓存位于 `.cache/huggingface/`；处理后的数据位于 `data/wmt14/`；训练日志和检查点位于 `runs/transformer-base/`。完整预处理包含约 450 万对句子，需要相应的磁盘空间和处理时间。

希望先观察一次前向、反向和参数更新时，准备好本地 WMT14 原始缓存后运行：

```bash
python scripts/debug_training.py
```

该入口使用独立的小样本数据、64 维模型和一次 CPU 参数更新。VS Code 按 F5 选择“Transformer：单步训练一轮”，具体断点位置见 [单步调试指南](docs/debugging.md)。

### 3. 翻译与评估

训练生成 `best.pt` 后，可直接翻译英文：

```bash
python evaluate.py --checkpoint runs/transformer-base/best.pt --text "Is Europe's elite ready to do business with Britain?"
```

检查点内包含模型、BPE 规则和词表。完整测试集评估使用与该检查点匹配的预处理数据：

```bash
python evaluate.py --checkpoint runs/transformer-base/best.pt --split test --beam-size 4 --length-penalty 0.6 --max-new-tokens 256
```

模型权重保存在本地 `runs/` 中。仓库保存轻量实验记录，克隆后可通过训练生成检查点。

### 4. 复核已归档的评分

只使用仓库中的参考译文和模型译文，即可在 CPU 上重新计算测试分数：

```bash
python -m sacrebleu experiments/wmt14-en-de/transformer-base/references.de -i experiments/wmt14-en-de/transformer-base/hypotheses.de -m bleu chrf --tokenize 13a
```

本次评分版本为 SacreBLEU 2.6.0。生成图表和重新导出实验材料的方法见 [实验报告](experiments/wmt14-en-de/transformer-base/README.md#重新导出实验材料)。

## 文档导航

| 想了解什么 | 入口 |
| --- | --- |
| 模块职责、输入输出、两种掩码 | [架构说明](docs/architecture.md) |
| Tokenizer、共享 BPE、特殊 token、数据目录 | [数据流水线](docs/data-pipeline.md) |
| 环境配置、完整训练、恢复、SwanLab、评估 | [服务器训练指南](docs/server-training.md) |
| 跟踪一批数据如何完成一次参数更新 | [单步调试指南](docs/debugging.md) |
| 实验设置、结果、译文与原论文对照 | [WMT14 实验报告](experiments/wmt14-en-de/transformer-base/README.md) |
| 理解检查与汇报问答 | [核心问题梳理](docs/questions.md) |
| 逐模块实现顺序 | [源码目录说明](src/transformer/README.md) |
| 学习快照与历史记录 | [文档索引](docs/README.md) |
| 汇报演示材料 | [Transformer 梳理.pptx](slides/Transformer%20梳理.pptx) |

## 项目结构

```text
transformer-all-in-one/
├── src/transformer/       # 核心函数、模型模块、数据、训练与生成
├── configs/               # Base 配置与小样本调试配置
├── scripts/               # 服务器启动、单步调试、实验材料导出
├── experiments/           # 可提交的配置、指标、完整译文和曲线
├── docs/                  # 原理说明、操作指南、问题与学习日志
├── slides/                # 汇报 PPT、结构图与素材
├── .vscode/launch.json    # 可共享的单步调试入口
├── train.py               # 训练命令入口
├── evaluate.py            # 单句翻译与测试评估入口
└── pyproject.toml         # 可编辑安装与依赖配置
```

`data/`、`runs/` 和 `.cache/` 在本地生成，并由 Git 忽略。新增实验按“数据集 / 实验名”归档到 `experiments/`。

## 参考资料

- [Attention Is All You Need](https://arxiv.org/html/1706.03762v7) · [本地 PDF](docs/1706.03762v7.pdf)
- [PyTorch Transformer 源码](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- [WMT14 数据](https://huggingface.co/datasets/wmt/wmt14)、[subword-nmt](https://github.com/rsennrich/subword-nmt)、[SacreBLEU](https://github.com/mjpost/sacrebleu)
