# 模型与代码架构

模型接收源语言 token 编号和目标前缀编号，输出每个目标位置的词表预测分数。数据准备、模型计算、训练更新和推理解码分别由独立模块负责。

## 输入输出与整体流程

先约定形状符号：`B` 为批大小，`S` 为源序列长度，`T` 为目标输入长度，`D` 为模型隐藏维度，`V` 为词表大小。

```mermaid
flowchart TD
    A[英文文本] --> B[Moses / BPE / 词表]
    B --> C["源编号 [B,S]"]
    C --> E[Embedding / 正弦位置编码]
    E --> F[Encoder：6 层]
    F --> G["memory [B,S,D]"]
    H["目标前缀编号 [B,T]"] --> I[Embedding / 正弦位置编码]
    I --> J[Decoder：6 层]
    G --> J
    J --> K[词表投影]
    K --> L["logits [B,T,V]"]
    L --> M[训练：交叉熵 / 反向传播]
    L --> N[推理：选择下一个 token]
```

训练时目标前缀来自参考译文向右移位后的序列；推理时前缀来自已经生成的 token。`Seq2SeqTransformer.forward()` 将这些步骤中的模型部分串联起来。

## 文件职责

| 文件 | 主要职责 |
| --- | --- |
| [functional.py](../src/transformer/functional.py) | 缩放点积注意力、因果掩码和填充掩码 |
| [modules/attention.py](../src/transformer/modules/attention.py) | Q/K/V 投影、拆头、注意力计算、合头与输出投影 |
| [modules/feedforward.py](../src/transformer/modules/feedforward.py) | 逐位置两层线性变换与 ReLU |
| [modules/embeddings.py](../src/transformer/modules/embeddings.py) | token 嵌入缩放、固定正弦位置编码、输入 Dropout |
| [modules/transformer.py](../src/transformer/modules/transformer.py) | EncoderLayer / DecoderLayer、多层堆叠、主体连接 |
| [model.py](../src/transformer/model.py) | 编号到 logits 的完整模型、掩码构造与权重共享 |
| [data.py](../src/transformer/data.py) | 语料处理、BPE、词表、磁盘数据、组批与 PAD |
| [training.py](../src/transformer/training.py) | 损失、优化器、学习率、累积、验证、保存与恢复 |
| [generation.py](../src/transformer/generation.py) | 束搜索和译文还原 |
| [tracking.py](../src/transformer/tracking.py) | 可选 SwanLab 记录 |
| [config.py](../src/transformer/config.py) | TOML / JSON 配置、项目路径与指纹 |

根目录的 `train.py`、`evaluate.py` 负责命令行入口。`src` 布局通过 `pip install -e .` 将 `transformer` 安装到环境中，源码修改会直接用于本地运行。

## 层内部的计算顺序

Encoder 层包含“自注意力 → FFN”两个子层。每个子层都依次执行分支计算、Dropout、残差相加和 LayerNorm，即 Post-LN。

Decoder 层包含三个子层：

1. 目标侧掩码自注意力：Q/K/V 来自当前目标表示。
2. 交叉注意力：Q 来自更新后的目标表示，K/V 来自 Encoder 的 `memory`。
3. 逐位置 FFN。

每层保持输入输出的隐藏维度，`nn.ModuleList` 按顺序保存独立创建的层，各层拥有各自参数。所有 Decoder 层读取同一份 Encoder 最终输出。

## 多头注意力的形状

继续约定：`H` 为头数，`Dh` 为每头维度，满足 `D = H × Dh`；`Lq` 为查询长度，`Lk` 为键和值的长度。Base 设置为 `D=512`、`H=8`、`Dh=64`。

| 步骤 | 张量形状 |
| --- | --- |
| 三个输入 | Q 输入 `[B,Lq,D]`，K/V 输入 `[B,Lk,D]` |
| 线性投影 | 各自保持最后一维为 `D` |
| 拆头 | `view(B,L,H,Dh)` 后 `transpose(1,2)`，得到 `[B,H,L,Dh]` |
| Q 与 K 转置相乘、缩放 | 分数 `[B,H,Lq,Lk]` |
| 掩码、Softmax、注意力 Dropout | 权重 `[B,H,Lq,Lk]` |
| 权重与 V 相乘 | 每头输出 `[B,H,Lq,Dh]` |
| 合头 | 转置、`contiguous()`、`view()`，得到 `[B,Lq,D]` |
| 输出投影 | `[B,Lq,D]` |

注意力函数返回的 `weights` 为 Dropout 后实际参与计算的权重；评估模式会关闭 Dropout。

## 两类掩码如何传递

本项目的布尔掩码以 `True` 表示屏蔽。它们作用于 Softmax 之前的注意力分数，对应位置填入负无穷。

| 注意力位置 | Q 来源 | K/V 来源 | 因果掩码 | 填充掩码 |
| --- | --- | --- | --- | --- |
| Encoder 自注意力 | 源表示 | 源表示 | 默认空 | 源 `[B,S]` |
| Decoder 自注意力 | 目标表示 | 目标表示 | 目标 `[T,T]` | 目标 `[B,T]` |
| Decoder 交叉注意力 | 目标表示 | memory | 默认空 | 源 `[B,S]` |

填充掩码从 `[B,Lk]` 扩展到 `[B,1,1,Lk]`，广播到各头和各查询行。因果掩码 `[T,T]` 广播到每个批次、每个头。两个条件共同屏蔽“PAD 键位置”和“未来键位置”。数据中的 EOS / BOS 保证常规输入至少有一个可读取的键。

## 权重与正则化

两侧 Embedding 和输出投影在共享模式下引用同一个 `[V,D]` 参数，三处梯度汇总更新。两层 FFN 使用 `nn.Linear` 和 ReLU，输出 Dropout 位于残差分支；注意力权重上另有一次 Dropout。正弦位置编码通过 `register_buffer()` 随模型保存和迁移设备。

本项目采用 PyTorch 基础算子、`nn.Linear`、`nn.LayerNorm`、`nn.Embedding` 与自动求导，自行组合注意力、模型层和训练流程。模块接口与职责可以对照 [PyTorch Transformer 源码](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/transformer.py) 阅读，实际执行路径以仓库源码为准。
