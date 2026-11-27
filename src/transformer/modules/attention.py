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
        self.dropout = dropout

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
        query = query.view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, value_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 保留四维布局，直接计算各头注意力。
        output, weights = scaled_dot_product_attention(
            query,
            key,
            value,
            mask=mask,
            key_padding_mask=key_padding_mask,
            dropout=self.dropout,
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