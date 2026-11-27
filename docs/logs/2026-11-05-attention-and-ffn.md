# Transformer 实现记录：注意力与前馈网络

日期：2026-11-05

本阶段完成基础前馈网络、缩放点积注意力、因果掩码、填充掩码，以及带注意力权重 Dropout 的多头注意力。本文保存整理后的代码，作为后续实现 Encoder、Decoder 的基础。

## 1. 文件架构与设计思路

参考 PyTorch 将函数式计算与模块类分开的组织方式：基础计算放在 `functional.py`，持有参数、子模块或配置的组件放在 `modules/`，完整任务模型和训练入口放在外层。

```text
transformer-all-in-one/
├── src/
│   └── transformer/
│       ├── __init__.py
│       ├── functional.py       # 注意力核心计算、掩码构造
│       ├── config.py           # 配置，待实现
│       ├── model.py            # 完整任务模型，待实现
│       └── modules/
│           ├── __init__.py
│           ├── attention.py    # MultiheadAttention
│           ├── feedforward.py  # FeedForward
│           ├── embeddings.py   # 词嵌入、位置编码，待实现
│           └── transformer.py  # 单层、堆叠与 Transformer 主体，待实现
├── train.py                    # 训练入口，待实现
└── docs/
    └── logs/                   # 阶段学习记录
```

### 职责划分

| 文件 | 职责 |
|---|---|
| `functional.py` | 接收张量、掩码及计算配置，执行注意力计算；不持有可学习参数 |
| `modules/attention.py` | 保存投影层、头数及 Dropout 概率，组织投影、拆头、注意力计算、合头和输出投影 |
| `modules/feedforward.py` | 保存两个线性层和激活模块，分别变换每个位置的特征 |
| `modules/embeddings.py` | 后续实现词嵌入与位置编码 |
| `modules/transformer.py` | 后续组合注意力、FFN、残差和归一化，再组织多层堆叠 |
| `model.py` | 后续连接词嵌入、位置编码、Transformer 主体与词表输出层 |
| `train.py` | 后续负责数据准备、损失计算及训练流程 |

类在 `__init__` 中创建并保存组件，在 `forward` 中组织数据流。更大的模块通过组合已有组件构建，例如 Encoder 层使用多头注意力与 FFN。

本项目保留独立的 `FeedForward` 类，方便理解与复用；PyTorch 的 Transformer 层则直接持有前馈组件，并通过 `_ff_block()` 方法组织计算。注意力函数与多头注意力类也保留各自清晰的职责。

### 张量与掩码约定

| 符号 | 含义 |
|---|---|
| `B` | 批大小 |
| `H` | 注意力头数 |
| `L` | 序列长度 |
| `Lq` | 查询序列长度 |
| `Lk` | 键和值的序列长度 |
| `Dk` | 查询和键的特征维度 |
| `Dv` | 值的特征维度 |
| `d_model` | 模型表示维度 |
| `d_ff` | FFN 中间层维度 |
| `head_dim` | 每个头的维度，等于 `d_model // num_heads` |

- 使用 batch-first 布局，模块之间的序列表示为 `[B, L, d_model]`。
- 布尔掩码中，`True` 表示屏蔽，`False` 表示允许关注。
- `mask` 描述查询与键之间的访问限制；因果掩码用它屏蔽未来位置。
- `key_padding_mask` 为 `[B, Lk]`，标记每个样本中的 PAD 键位置。
- Dropout 概率由多头注意力初始化时配置，训练状态由 `.train()` / `.eval()` 管理，再显式传给核心函数。
- 核心函数返回 Dropout 后实际参与值汇聚的权重，因此训练时每行权重之和不一定为 1。

## 2. functional.py：核心计算与掩码

对应文件：[src/transformer/functional.py](../../src/transformer/functional.py)。

单头或多头查询、键、值进入函数后，依次进行点积、缩放、掩码屏蔽、Softmax、Dropout 和值向量汇聚。

```python
"""注意力核心计算与掩码构造。

布尔掩码约定：True 表示屏蔽，False 表示允许关注。
"""

import math

import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    query,
    key,
    value,
    mask=None,
    key_padding_mask=None,
    dropout_p=0.0,
    training=False,
):
    """计算缩放点积注意力，支持单头和多头输入。

    单头输入：
        query: [B, Lq, Dk]
        key:   [B, Lk, Dk]
        value: [B, Lk, Dv]

    多头输入：
        query: [B, H, Lq, Dk]
        key:   [B, H, Lk, Dk]
        value: [B, H, Lk, Dv]

    掩码：
        mask: [Lq, Lk]，或可广播到分数矩阵的布尔张量。
        key_padding_mask: [B, Lk] 的布尔张量。
        每个查询至少需要保留一个允许关注的键。

    返回：
        output: 与 query 的前面维度相同，最后一维为 Dv。
        weights: 单头为 [B, Lq, Lk]，
                 多头为 [B, H, Lq, Lk]。
                 返回的是 Dropout 后实际参与计算的权重。
    """

    # 1. 计算查询与键之间的相关性分数。
    score = query @ key.transpose(-2, -1)

    # 2. 使用查询和键的特征维度进行缩放。
    d_k = query.size(-1)
    score = score / math.sqrt(d_k)

    # 3. 屏蔽 PAD 键位置。
    if key_padding_mask is not None:
        # 单头：[B, Lk] -> [B, 1, Lk]
        padding_mask = key_padding_mask.unsqueeze(1)

        if score.ndim == 4:
            # 多头：[B, 1, Lk] -> [B, 1, 1, Lk]
            padding_mask = padding_mask.unsqueeze(1)

        score = score.masked_fill(
            padding_mask,
            float("-inf"),
        )

    # 4. 应用注意力掩码，例如因果掩码。
    if mask is not None:
        score = score.masked_fill(
            mask,
            float("-inf"),
        )

    # 5. 沿键位置维度归一化。
    weights = torch.softmax(score, dim=-1)

    # 6. 训练时对注意力权重执行 Dropout。
    weights = F.dropout(
        weights,
        p=dropout_p,
        training=training,
    )

    # 7. 根据权重汇聚值向量。
    output = weights @ value

    return output, weights


def make_causal_mask(seq_len, device=None):
    """构造因果掩码，形状为 [seq_len, seq_len]。

    主对角线上方为 True，屏蔽未来位置。
    主对角线及其下方为 False，允许关注自己和过去位置。
    """
    mask = torch.ones(
        seq_len,
        seq_len,
        dtype=torch.bool,
        device=device,
    )

    return torch.triu(mask, diagonal=1)


def make_padding_mask(token_ids, pad_id):
    """标记 PAD 位置，返回 [B, L] 的布尔张量。

    token_ids: 已完成填充的整数 token 编号。
    pad_id: PAD 的编号。
    """
    return token_ids == pad_id
```

## 3. modules/attention.py：多头注意力

对应文件：[src/transformer/modules/attention.py](../../src/transformer/modules/attention.py)。

输入为尚未经过本模块投影的查询、键、值表示。输出为每个查询位置的新表示，以及各个头的注意力权重。

```text
输入表示 [B, L, d_model]
    ↓ 线性投影
查询、键、值表示
    ↓ view + transpose
分头表示 [B, H, L, head_dim]
    ↓ 缩放点积注意力
各头输出 [B, H, Lq, head_dim]
    ↓ transpose + contiguous + view
拼接结果 [B, Lq, d_model]
    ↓ 输出投影
最终输出 [B, Lq, d_model]
```

查询与键、值的序列长度可以不同，代码分别读取各自长度。多头核心计算直接使用四维张量，不需要将批次和头合并。

```python
"""多头注意力模块。"""

from torch import nn

from ..functional import scaled_dot_product_attention


class MultiheadAttention(nn.Module):
    """使用 batch-first 布局的多头注意力。

    输入：
        query: [B, Lq, d_model]
        key:   [B, Lk, d_model]
        value: [B, Lk, d_model]

    返回：
        output:  [B, Lq, d_model]
        weights: [B, num_heads, Lq, Lk]

    自注意力时，三个输入可以来自同一份表示。
    交叉注意力时，查询和键、值可以来自不同序列。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 先检查头数，避免取余或除法时除以零。
        if num_heads <= 0:
            raise ValueError("num_heads 必须大于 0")

        if d_model <= 0:
            raise ValueError("d_model 必须大于 0")

        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除")

        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 0 到 1 之间")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout

        # 投影后仍保持完整模型维度，再拆分为多个头。
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        query,
        key,
        value,
        mask=None,
        key_padding_mask=None,
    ):
        # 读取拆头前的批大小和各自序列长度。
        batch_size = query.size(0)
        query_len = query.size(1)
        key_len = key.size(1)
        value_len = value.size(1)

        # 1. 分别生成查询、键和值表示。
        query = self.q_proj(query)
        key = self.k_proj(key)
        value = self.v_proj(value)

        # 2. 拆头。
        # [B, L, d_model]
        # -> [B, L, num_heads, head_dim]
        # -> [B, num_heads, L, head_dim]
        query = query.view(
            batch_size,
            query_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        key = key.view(
            batch_size,
            key_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        value = value.view(
            batch_size,
            value_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        # 3. 保留四维布局，直接计算各头注意力。
        output, weights = scaled_dot_product_attention(
            query,
            key,
            value,
            mask=mask,
            key_padding_mask=key_padding_mask,
            dropout_p=self.dropout_p,
            training=self.training,
        )

        # 4. 合头。
        # [B, num_heads, Lq, head_dim]
        # -> [B, Lq, num_heads, head_dim]
        output = output.transpose(1, 2)

        # -> [B, Lq, d_model]
        output = output.contiguous().view(
            batch_size,
            query_len,
            self.d_model,
        )

        # 5. 组合各头的特征。
        output = self.out_proj(output)

        return output, weights
```

## 4. modules/feedforward.py：逐位置前馈网络

对应文件：[src/transformer/modules/feedforward.py](../../src/transformer/modules/feedforward.py)。

每个位置独立经过两层线性变换与 ReLU，所有位置共享同一组参数。本阶段保留基础前馈计算，残差连接、子层输出 Dropout 和 LayerNorm 后续由 Encoder/Decoder 层组织。

```python
"""逐位置前馈网络。"""

import torch
from torch import nn


class FeedForward(nn.Module):
    """对每个位置独立应用同一组前馈网络参数。

    输入：
        x: [B, L, d_model] 的浮点表示。

    中间表示：
        [B, L, d_ff]

    输出：
        [B, L, d_model]

    各位置共享参数，但本模块内部不混合不同位置的信息。
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)

        return x
```

## 5. 待实现文件

以下文件暂留空：

```text
src/transformer/__init__.py
src/transformer/modules/__init__.py
src/transformer/config.py
src/transformer/modules/embeddings.py
```

### modules/transformer.py

```python
"""待实现：
TransformerEncoderLayer
TransformerDecoderLayer
TransformerEncoder
TransformerDecoder
Transformer
"""
```

### model.py

```python
"""待实现：连接词嵌入、位置编码、Transformer 主体和词表投影的完整模型。"""
```

### train.py

```python
"""待实现：数据准备及训练入口。"""
```

下一阶段：组合多头自注意力、FFN、残差连接与 LayerNorm，实现 `TransformerEncoderLayer`。
