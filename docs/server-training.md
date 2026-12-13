# WMT14 英语到德语：服务器训练指南

项目提供完整流程：WMT14 → Moses 初步分词 → 共享 BPE → 共享词表 → 磁盘编号数据 → Transformer 训练 → 译文和 SacreBLEU。

已完成的 RTX 4090 / 100,000 次更新实验见 [WMT14 实验报告](../experiments/wmt14-en-de/transformer-base/README.md)。学习模型结构可先阅读 [架构说明](architecture.md)，观察一次 CPU 参数更新见 [单步调试指南](debugging.md)。

## 1. 环境和项目传输

在服务器的项目根目录执行：

```bash
conda env create -f environment.yml
conda activate transformer
```

先根据 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)选择与服务器 GPU、驱动匹配的 CUDA 轮子。下面以 CUDA 12.8 轮子为例：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

最后一行应显示 CUDA 可用。项目依赖由 `pyproject.toml` 管理，运行环境版本另存到实验目录的 `environment.json`。训练入口使用单进程、单 GPU；通过 `CUDA_VISIBLE_DEVICES=0` 选择物理显卡。

项目代码可以通过 Git 或文件传输同步。`.cache/`、`data/wmt14/`、`runs/` 已加入 Git 忽略；需要复用本机数据时，另外复制这些目录。已经生成完整 `prepared.json` 的 `data/wmt14/` 可以直接用于训练。

## 2. 完整准备数据

```bash
python -m transformer.data --workers 8
```

默认使用 Hugging Face `wmt/wmt14` 的 `de-en` 配置，英文为源语言、德文为目标语言。使用该版本已有的 train、validation、test 划分。下载缓存位于项目 `.cache/huggingface/`。

处理阶段依次为：

1. 对各个划分做 Moses 标点规范化和分词，保留大小写，保留原始参考译文。
2. 在完整训练集的英德文本上共同学习 32,000 次 BPE 合并。
3. 用相同规则切分全部划分，只从训练集统计共享词表，最多保留 37,000 个 token（含四个特殊 token）。实际规模记录在 `prepared.json`。
4. Encoder 源序列添加 EOS；目标序列添加 BOS 和 EOS。
5. 训练样本按添加特殊标记后的子词长度过滤，默认两侧均至多 256。验证、测试保持完整长度。
6. 将 token 编号、偏移量和参考文本行号写入磁盘索引数据。

每个阶段完成后写入元数据标记。重复同一命令时复用配置一致的完整阶段；中断时留下的 `.part` 文件会在重新执行相应阶段时覆盖。旧版仅导出的两份 `.tok` 缺少原始参考文本和完成标记，完整准备命令会为它们重新生成配套文件。

目录如下：

```text
data/wmt14/
├── tokenized/       # train/validation/test 的 .tok、.raw 与完成标记
├── bpe/             # bpe.codes、共享 vocab.json、各划分的 .bpe
├── encoded/         # 各划分的连续编号、偏移索引、原始行号和元数据
└── prepared.json    # 数据版本标识、有效样本数、长度和 UNK 统计
```

也可以分阶段执行：

```bash
python -m transformer.data --stage tokenize --workers 8
python -m transformer.data --stage bpe
python -m transformer.data --stage encode
```

`--force` 重新生成指定阶段，输入或设置变化后应继续运行后续阶段直至更新 `prepared.json`。`--revision COMMIT` 可固定 Hub 数据仓库的提交。小规模实验请使用独立目录，例如：

```bash
python -m transformer.data --data-dir data/wmt14-small --train-limit 100000 --workers 8
```

该命令的 BPE、词表和模型训练语料都采用这份训练子集；正式配置使用完整训练集。

## 3. 开始训练

```bash
python train.py --config configs/transformer-base.toml --device cuda
```

或将准备和训练串联执行：

```bash
bash scripts/train_server.sh
```

Base 配置：Encoder、Decoder 各 6 层，表示维度 512，FFN 维度 2048，8 头，Post-LN，Dropout 0.1。英德 Embedding 和词表投影共享权重。使用 Adam（beta1=0.9、beta2=0.98、epsilon=1e-9），4,000 次更新预热，随后按更新步数的平方根倒数衰减，训练标签平滑为 0.1，默认训练 100,000 次参数更新。

默认每个微批的 token 预算为 2,048，累积 12 个微批更新一次。预算依据补齐后的长度计算，实际有效目标 token 数写入日志。梯度累积按整组有效目标 token 总数归一化。CUDA 上自动优先 BF16，其次 FP16；FP16 使用 GradScaler，FP32 可通过 `--precision float32` 指定。

GPU 显存占用取决于句长、词表和设备。首次训练可调小每批预算，并相应增加累积次数，例如：

```bash
python train.py --device cuda --tokens-per-batch 512 --accumulation-steps 48
```

`model.max_len` 默认 1024，用于位置编码。启动时会核对训练、验证的最长序列。若超出，调整配置后启动。

## 4. 日志、检查点与恢复

默认产物：

```text
runs/transformer-base/
├── config.json
├── environment.json
├── metrics.jsonl
├── latest.pt
└── best.pt
```

日志包括训练平滑损失、学习率、梯度范数、有效 token 数、吞吐量、验证 NLL 与困惑度。默认每 1,000 步验证并保存 latest，验证 NLL 改善时保存 best。

检查点保存模型、优化器、GradScaler、随机数状态、epoch、已消费的批次数，以及 BPE、词表和数据标识。恢复命令：

```bash
python train.py --config configs/transformer-base.toml --device cuda --resume auto
```

首次通过命令行调整过批次或其他训练设置时，恢复时使用相同参数，或将它们写入配置文件。样本顺序和参数更新相关配置会做一致性核对；`max_steps`、日志间隔和工作进程数可调整。

Ctrl+C 和 SIGTERM 会请求在当前更新结束后保存。`latest.pt` 按完成的更新边界恢复；强制终止时使用最近一次完整检查点。

后台运行示例：

```bash
mkdir -p runs
nohup bash scripts/train_server.sh > runs/server.log 2>&1 &
tail -f runs/server.log
```

## 5. 翻译和评估

单句翻译：

```bash
python evaluate.py --checkpoint runs/transformer-base/best.pt --device cuda \
  --text "The committee adopted the report."
```

测试集评估：

```bash
python evaluate.py --checkpoint runs/transformer-base/best.pt --device cuda \
  --split test --beam-size 4 --length-penalty 0.6 --max-new-tokens 256
```

输出包含去 BPE、去词级分词后的德文译文，原始参考译文，SacreBLEU、chrF 和完整指标签名。`--limit 100` 可先查看部分样本；正式结果使用完整划分。当前束搜索逐步重算 Decoder 前缀，Encoder 只计算一次。

## 6. 与论文对照时记录的设置

本项目以[原论文](https://arxiv.org/html/1706.03762v7)的 Base 架构和优化策略为起点，并记录以下实现选择：

- 使用当前 WMT14 Hub 数据配置、Moses Python 预处理、32,000 次 BPE 合并及最多 37,000 的共享词表；最终词表规模由数据决定。
- 使用单 GPU 和梯度累积，实际每次更新的 token 数由组批结果决定。论文报告的是 8 张 P100 和每批约 25,000 个源、目标 token。
- 标签平滑采用 PyTorch `cross_entropy` 的定义；梯度裁剪阈值默认 1.0。
- `best.pt` 按验证 NLL 选择，评估使用单个检查点。论文最终实验包含检查点平均。
- 指标采用 [SacreBLEU](https://github.com/mjpost/sacrebleu) 的去分词输入、13a 分词和混合大小写，并保存签名。汇报对照历史 BLEU 时同时列出评分方式、句子数和生成长度上限。

上述数据处理、分词规则由 [sacremoses](https://github.com/hplt-project/sacremoses) 和 [subword-nmt](https://github.com/rsennrich/subword-nmt) 完成。手写注意力、Encoder、Decoder 和训练循环位于项目源码中。

## SwanLab 训练监控

在服务器项目目录安装可选监控依赖，并按提示登录自己的账号：

```bash
python -m pip install -e ".[monitor]"
swanlab login
```

启用云端监控：

```bash
python train.py --device cuda --swanlab
```

也可以由完整准备脚本启动：

```bash
bash scripts/train_server.sh --swanlab
```

恢复训练并记录到 SwanLab：

```bash
python train.py --device cuda --resume auto --swanlab
```

在本机浏览器打开终端给出的实验链接，即可查看曲线。项目默认名为 `transformer-all-in-one`；项目名和实验名可在 TOML 的 `[tracking]` 中调整。默认每 50 次参数更新记录训练指标，每 1,000 次更新记录验证指标；预处理阶段继续通过终端日志查看。

指标包含 `train/loss`、`train/learning_rate`、`train/gradient_norm`、`train/target_tokens_per_second`、`validation/nll` 和 `validation/perplexity`。横轴使用实际参数更新步数。实验 ID 存到输出目录的 `swanlab-run.json`，SDK 日志存到 `swanlog/`；恢复时沿用实验 ID。原有 `metrics.jsonl` 和检查点继续保存。

离线记录可使用 `--swanlab-mode offline`，SwanLab 默认为关闭状态。SDK 使用方式参考 [初始化](https://docs.swanlab.cn/api/py-init.html)、[记录指标](https://docs.swanlab.cn/api/py-log.html)。

## 本机集成验证记录

2026-11-26 使用本地缓存中的真实 WMT14 小样本（12 对训练、4 对验证、4 对测试），在 Windows、Python 3.11、PyTorch 2.15.0 CPU 环境完成：双进程 Moses 预处理、共享 BPE、词表与二进制编码、DataLoader 工作进程、梯度累积、验证和保存。连续训练 4 步与训练 2 步后恢复至 4 步，跨越 epoch 后模型所有参数的最大差值为 0。单句生成、束搜索、SacreBLEU/chrF 输出均已跑通。

随后已在 RTX 4090、PyTorch 2.8.0+cu128、BF16 环境完成完整训练与 3,003 句测试评估，指标和实际环境见 [实验归档](../experiments/wmt14-en-de/transformer-base/README.md)。

SwanLab 0.10.6 已在离线模式下接入小样本恢复训练，完成训练与验证指标写入、实验 ID 保存和 SDK 结束刷新。Windows 本机使用 SDK 时可设置 `PYTHONUTF8=1`，统一子进程文本编码。
