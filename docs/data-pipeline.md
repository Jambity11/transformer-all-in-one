# 数据、Tokenizer 与模型输入

文本先经过 Moses 与 BPE 转换成子词，再通过词表转换为整数编号；模型内部的 Embedding 将编号映射为向量。因此，Tokenizer 位于经典 Transformer 图中 Input Embedding 的前面。

## 完整数据路径

```mermaid
flowchart LR
    A[WMT14 平行文本] --> B[Moses 规范化 / 分词]
    B --> C[英德共享 BPE]
    C --> D[共享词表映射]
    D --> E[特殊 token / 长度过滤]
    E --> F[磁盘编号索引]
    F --> G[按长度组批 / 动态 PAD]
    G --> H[Embedding / Transformer]
```

BPE 规则和词表只从训练集学习，随后固定用于验证、测试和推理。Tokenizer 的统计训练先于 Transformer 参数训练进行。

## 数据来源与实际规模

使用 Hugging Face [`wmt/wmt14`](https://huggingface.co/datasets/wmt/wmt14) 的 `de-en` 配置，翻译方向为英语到德语，沿用数据集已有划分。

| 划分 | 原始句对数 | 本次编码后的句对数 |
| --- | ---: | ---: |
| train | 4,508,785 | 4,507,509 |
| validation | 3,000 | 3,000 |
| test | 3,003 | 3,003 |

训练集按添加特殊 token 后的两侧子词长度过滤，默认各至多 256；验证、测试保留完整长度。实际词表为 36,456 个 token，BPE 合并次数为 32,000。详细设置见 [实验报告](../experiments/wmt14-en-de/transformer-base/README.md)。

## 每个阶段做什么

1. **Moses**：规范化标点并将词与标点分开，保留大小写；同时保存原始参考文本。
2. **BPE**：从训练集英德文本共同学习合并规则，再切分三个划分。子词片段使用 `@@` 标识词内延续。
3. **词表**：按训练集子词统计构造共享词表，配置上限为 37,000，包含四个特殊 token。
4. **编码**：源序列末尾添加 EOS，目标序列添加 BOS 和 EOS，保存为紧凑的编号与偏移索引。
5. **组批**：按长度接近的样本形成微批，在当前微批内用 PAD 补齐。

| 特殊 token | 编号 | 用途 |
| --- | ---: | --- |
| `<pad>` | 0 | 补齐批内序列；损失忽略这些标签 |
| `<unk>` | 1 | 表示词表覆盖之外的子词 |
| `<bos>` | 2 | 目标生成的起点 |
| `<eos>` | 3 | 标记序列结束 |

BPE 规则由 [subword-nmt](https://github.com/rsennrich/subword-nmt) 学习和应用，词级预处理采用 [sacremoses](https://github.com/hplt-project/sacremoses)。

## 输入、标签与掩码

约定 `B` 为批大小、`S` 为批内源长度、`T` 为目标输入长度、`V` 为词表大小。DataLoader 提供源编号与含 BOS/EOS 的目标编号。

```python
tgt_input = tgt_ids[:, :-1]
labels = tgt_ids[:, 1:]
logits = model(src_ids, tgt_input)
```

`tgt_input` 和 `labels` 形状均为 `[B,T]`，预测分数为 `[B,T,V]`。每个目标位置预测下一个 token，标签为 PAD 的位置从损失统计中排除。模型根据编号生成填充掩码和目标因果掩码，广播过程见 [架构说明](architecture.md#两类掩码如何传递)。

## 本地文件放在哪里

| 路径 | 保存内容 |
| --- | --- |
| `.cache/huggingface/` | Hub 下载缓存与 datasets Arrow 缓存 |
| `data/wmt14/tokenized/` | Moses 文本与原始参考文本 |
| `data/wmt14/bpe/` | BPE 文本、合并规则、共享词表和阶段元数据 |
| `data/wmt14/encoded/` | 各划分的编号、偏移、原始行号索引 |
| `data/wmt14/prepared.json` | 数据配置、样本数和指纹 |
| `data/wmt14-debug/` | 独立的调试小样本产物 |

缓存保留原始语料，`data/` 保存项目生成的处理结果，二者用途不同，均占用磁盘。训练完成后，检查点还会保存 BPE 规则与词表，供单句推理使用。迁移到服务器时可直接复制完整的 `data/wmt14/` 及元数据，复用已有 Tokenizer 和编码结果。

## 准备命令

项目根目录完整准备：

```bash
python -m transformer.data --workers 8
```

分阶段运行便于观察产物：

```bash
python -m transformer.data --stage tokenize --workers 8
python -m transformer.data --stage bpe
python -m transformer.data --stage encode
```

本次数据版本可通过 `--revision b199e406369ec1b7634206d3ded5ba45de2fe696` 固定。阶段配置保持一致时复用完整产物，数据指纹用于检查训练和评估输入的一致性。首次缓存下载、重新处理及数据迁移的操作详见 [服务器训练指南](server-training.md)。
