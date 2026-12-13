# WMT14 英语 → 德语：Transformer Base

单张 RTX 4090 完成 100,000 次参数更新，验证最优检查点位于 step 99,000。该检查点在完整 3,003 句测试集上的 **SacreBLEU 为 25.4749，chrF 为 56.3403**。

## 实验设置

| 项目 | 实际设置 |
| --- | --- |
| 数据来源 | Hugging Face `wmt/wmt14`，`de-en` 配置 |
| 原始划分 | 训练 4,508,785 / 验证 3,000 / 测试 3,003 对句子 |
| 实际训练样本 | 4,507,509 对，添加特殊 token 后两侧长度各至多 256 |
| 预处理 | Moses 标点规范化与分词，保留大小写 |
| 子词 | 从训练集英德两侧共同学习 32,000 次 BPE 合并 |
| 共享词表 | 36,456 个 token，包含 PAD / UNK / BOS / EOS |
| 模型 | Encoder 6 层，Decoder 6 层，Post-LN |
| 隐藏维度 / 注意力头 / FFN 维度 | 512 / 8 / 2,048 |
| 参数量 | 62,840,424；共享两侧 Embedding 与输出投影权重 |
| Dropout / 标签平滑 | 0.1 / 0.1 |
| 优化器 | Adam，beta1=0.9，beta2=0.98，epsilon=1e-9 |
| 学习率 | warmup 4,000 次更新后按步数平方根的倒数衰减 |
| 组批与累积 | 微批长度预算 2,048，梯度累积 12 个微批 |
| 梯度裁剪 / 随机种子 | 1.0 / 42 |
| 硬件与精度 | 单张 NVIDIA GeForce RTX 4090 24 GB，BF16 |
| 环境 | Ubuntu 22.04.5，Python 3.12.3，PyTorch 2.8.0+cu128 |
| 训练终点 | 100,000 次更新，日志 epoch=15（从 0 开始） |
| 检查点选择 | 按验证集普通 NLL 选择 `best.pt` |

逐项配置以 [config.json](config.json) 为准，主要依赖版本见 [environment.json](environment.json)。微批预算约束批大小和最大序列长度，实际有效目标 token 数记录在日志的 `target_tokens_per_update` 中。

## 结果

| 检查点 | 验证 NLL | 验证 PPL | 测试 SacreBLEU | 测试 chrF |
| --- | ---: | ---: | ---: | ---: |
| best，step 99,000 | 1.620635 | 5.056298 | **25.474895** | **56.340269** |
| latest，step 100,000 | 1.621975 | 5.063078 | — | — |

测试解码设置：beam size 4、length penalty 0.6、最多生成 256 个新 token、BF16；参考译文数为 1，句子数为 3,003。

评分记录 [metrics.json](metrics.json) 保留原始服务器检查点路径和数据指纹，指标签名如下：

```text
BLEU: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrF: nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
```

验证 PPL 是验证 NLL 取指数后的值。训练日志的 `train_loss` 含标签平滑，验证 `val_nll` 使用普通交叉熵；阅读曲线时分别关注它们随更新步数的变化。

## 训练曲线

![训练损失](figures/training-loss.png)

![验证 NLL](figures/validation-nll.png)

![学习率](figures/learning-rate.png)

训练指标每 50 次更新记录一次，共 2,000 条；验证每 1,000 次更新记录一次，共 100 条。图中保留原始记录点，SVG 版本可用于汇报排版。最终一次记录的训练损失为 3.0481，学习率约为 0.00013975。

## 翻译观察

[案例分析](examples.md) 展示与参考一致的输出、词汇选择问题和原文复制现象，并记录测试集行号。完整输出为 [hypotheses.de](hypotheses.de)，对应参考为 [references.de](references.de)。

## 与原论文对照

| 项目 | 原论文 Base | 本次实验 |
| --- | --- | --- |
| WMT14 英德 BLEU 报告值 | 27.3 | SacreBLEU 25.47 |
| Encoder / Decoder | 各 6 层 | 各 6 层 |
| 隐藏维度 / 头数 / FFN 维度 | 512 / 8 / 2,048 | 512 / 8 / 2,048 |
| 英德共享词表 | 约 37,000 | 36,456 |
| 训练设备 | 8 张 P100 | 1 张 RTX 4090 |
| 参数更新 | 100,000 | 100,000 |
| 最终模型选择 | 最后 5 个检查点平均 | 验证 NLL 最优的单个检查点 |
| 解码 | beam 4，长度惩罚 0.6 | beam 4，长度惩罚 0.6 |
| 最大输出长度 | 输入长度 + 50 | 固定上限 256 个新 token |

两项报告值差约 1.83。原论文采用当时的数据处理和 BLEU 评估流程，本项目使用当前 Hub 数据版本、Moses Python 工具链和带完整签名的 SacreBLEU；统一数据、评分及检查点平均后，可进一步分析实现与训练策略带来的影响。论文表 2 的 Base 结果和第 6 节解码说明见 [原文](https://arxiv.org/html/1706.03762v7)，评分签名的用途见 [SacreBLEU](https://github.com/mjpost/sacrebleu)。

## 归档内容与复核

| 文件 | 用途 |
| --- | --- |
| `config.json` / `environment.json` | 实际训练配置与依赖版本 |
| `swanlab-metadata.json` / `swanlab-run.json` | 原始硬件与运行环境记录、监控实验 ID |
| `training-metrics.jsonl` | 从训练输出目录复制的完整指标日志 |
| `training-curves.csv` | 按 step 合并后的训练、验证表格 |
| `summary.json` | 从原始日志提取的终点与最佳验证记录 |
| `metrics.json` | 完整测试集评分及签名 |
| `hypotheses.de` / `references.de` | 3,003 行模型译文及对应参考 |
| `examples.md` / `examples.json` | 人工选择的案例和测试集行号 |
| `figures/` | 从原始指标生成的 PNG / SVG 曲线 |
| `checksums.json` | 原始证据文件的大小与 SHA-256 |

原始数据版本对应 Hub revision：`b199e406369ec1b7634206d3ded5ba45de2fe696`。本次评估的数据指纹为：

```text
e793c9a81e8d0d290c7edd2fe3d6b511e7d954f0958f6b8d4217426205d49ff8
```

训练过程也可查看 [SwanLab 记录](https://swanlab.cn/@Jambity/transformer-all-in-one/runs/dd2027ab)。原始实验包中的 Git commit 字段为空；此报告通过实际配置、环境、数据指纹和产物校验值记录实验来源。

在项目根目录重新评分：

```bash
python -m pip install sacrebleu==2.6.0
python -m sacrebleu experiments/wmt14-en-de/transformer-base/references.de -i experiments/wmt14-en-de/transformer-base/hypotheses.de -m bleu chrf --tokenize 13a
```

### 重新导出实验材料

本地保留原始 `runs/transformer-base/` 时运行：

```bash
python -m pip install -e ".[report]"
python scripts/export_experiment.py
```

脚本复制轻量原始记录，重新计算 CSV、摘要、校验值并绘图。导出到其他目录时可设置 `--run-dir`、`--evaluation-dir`、`--output-dir`；默认评估目录为 `evaluation-test-step99000`。人工整理的案例与报告单独维护。

本地模型权重继续存放在 `runs/transformer-base/`。重新训练与推理的命令见 [服务器训练指南](../../../docs/server-training.md)。
