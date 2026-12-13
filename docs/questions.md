# Transformer 核心问题梳理

这里整理与本项目实现直接相关的原理问题，可作为源码阅读、汇报和面试复习的检查表。条目由项目学习过程归纳，参考链接集中在文末。

## 1. Q、K、V 从哪里来？

它们来自输入表示的三组独立线性投影。Encoder 自注意力中三组输入均来自源表示；Decoder 自注意力中均来自目标表示；交叉注意力中查询来自目标侧，键和值来自 Encoder 输出。

检查源码时，先确认 Q 的序列长度决定输出位置数，再确认 K/V 按同一组源位置对齐。对应代码：`modules/attention.py` 与 `modules/transformer.py`。

## 2. 为什么注意力分数要缩放？

先约定 `q`、`k` 为一个查询和一个键的向量，`d_k` 为它们的特征维度。在分量近似独立、零均值、单位方差的假设下，点积 `q · k` 的方差随 `d_k` 增长。除以 `sqrt(d_k)` 可控制分数尺度，减少 Softmax 过度集中引起的梯度问题。

对应代码：`functional.py` 中 `score / math.sqrt(d_k)`；原理来源为论文第 3.2.1 节。

## 3. 多头的 `view` 与 `transpose` 分别在做什么？

约定 `B` 为批大小、`L` 为序列长度、`D` 为隐藏维度、`H` 为头数、`Dh` 为每头维度，满足 `D = H × Dh`。

投影后的 `[B,L,D]` 先通过 `view` 将特征轴分为 `[H,Dh]`，再交换序列与头的轴得到 `[B,H,L,Dh]`。每个头独立在序列位置上计算注意力。合头时反向转置，再将每个位置的各头特征拼回 `[B,L,D]`。

`transpose` 改变张量的步长与维度顺序；合头处 `contiguous()` 按当前逻辑顺序准备连续内存布局，随后 `view` 合并相邻特征维度。

## 4. Padding mask 与 causal mask 如何配合？

Padding mask 标记某个样本中的 PAD 键位置；causal mask 标记某个查询行对应的未来键位置。它们通过广播覆盖同一份注意力分数，共同屏蔽满足任一条件的位置，再沿键轴执行 Softmax。完整的形状与三处注意力对应关系见 [架构说明](architecture.md#两类掩码如何传递)。

## 5. 注意力的复杂度如何计算？

约定 `n` 为序列长度、`d` 为模型隐藏维度、`h` 为头数。标准自注意力中，所有头合计的分数计算和加权求和时间为 `O(n²d)`；Q/K/V 与输出投影的时间为 `O(nd²)`。保存显式注意力权重需要 `O(hn²)` 空间，本文形状分析针对仓库中的显式矩阵实现。

交叉注意力中，设目标长度为 `t`、源长度为 `s`，分数与加权求和为 `O(tsd)`；当源、目标长度接近时回到平方级序列交互成本。

## 6. LayerNorm 在哪里做？

每个 token 沿自己的隐藏特征轴计算均值与方差，再使用可学习的缩放、偏移。本项目采用 Post-LN：子层输出经 Dropout 后与输入相加，再进行 LayerNorm。Encoder 每层两次，Decoder 每层三次。对应代码：`modules/transformer.py`。

## 7. 为什么注意力里有 Dropout，残差分支外面还有？

两处作用的张量不同：注意力 Dropout 作用于 Softmax 权重；子层输出 Dropout 作用于注意力或 FFN 输出表示。输入 Embedding 加位置编码后也有 Dropout。调用 `model.train()` / `model.eval()` 控制训练与评估行为。

## 8. 共享 BPE、共享词表、共享权重各自做什么？

共享 BPE 让英德文本使用同一套子词合并规则；共享词表让同一子词拥有统一编号；共享权重让源 Embedding、目标 Embedding、输出投影引用同一个参数。这三层选择分别发生于数据处理和模型初始化。本次实验启用了三者。

## 9. 训练与推理如何使用目标序列？

训练时采用 teacher forcing，将真实目标右移作为输入，一次计算各位置的下一个 token 分数；因果掩码限制每个位置读取的目标上下文。推理时从 BOS 开始，根据模型输出扩展前缀，通过束搜索保留候选，直到 EOS 或生成上限。

当前生成实现只运行一次 Encoder，每步重新计算 Decoder 前缀。后续可实现 KV cache，复用过去位置的键和值。

## 10. 如何解释此次实验结果？

完整测试集的 SacreBLEU 为 25.47、chrF 为 56.34。BLEU 汇总 n-gram 匹配与长度惩罚，chrF 汇总字符 n-gram 的精确率和召回率，适合结合具体译文观察。验证 NLL 用来选择检查点，训练平滑损失用来观察优化过程。

汇报时同时给出测试句数、评分签名、beam / 长度设置、检查点选择，并展示成功和失败样本。具体证据与论文对照见 [实验报告](../experiments/wmt14-en-de/transformer-base/README.md)。

## 参考与继续阅读

- [Attention Is All You Need](https://arxiv.org/html/1706.03762v7)：第 3 节模型、第 5 节训练、第 6 节结果。
- [PyTorch Transformer 源码](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py)：模块组织与调用接口，链接指向持续更新的 main 分支。
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)：带解释的模块实现，阅读时对照 LayerNorm 位置。
- [SacreBLEU](https://github.com/mjpost/sacrebleu)：语料级评分、chrF 与评估签名。

整理日期：2026-12-13。本项目训练环境与源码入口以实验归档和本地实现为准。
