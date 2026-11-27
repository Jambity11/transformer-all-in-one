"""Transformer 单层、堆叠与主体。"""

from torch import nn

from .attention import MultiheadAttention
from .feedforward import FeedForward


class TransformerEncoderLayer(nn.Module):
    """采用 Post-LN 结构的单个 Encoder 层。

    符号：
        B：批大小。
        L：源序列长度。
        d_model：每个 token 的表示维度。

    输入：
        x: [B, L, d_model] 的浮点表示。
        mask: 可选的 [L, L] 注意力掩码。
        key_padding_mask: 可选的 [B, L] 填充掩码。
        两种布尔掩码均以 True 表示屏蔽。

    输出：
        [B, L, d_model]，形状与输入相同。

    结构：
        自注意力 -> Dropout -> 残差相加 -> LayerNorm。
        FFN -> Dropout -> 残差相加 -> LayerNorm。

    普通 Encoder 自注意力通常不使用因果掩码。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 1. 两个负责特征计算的子模块。
        self.self_attn = MultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
        )

        # 2. 两个子层输出后的 Dropout。
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

        # 3. 两个子层各自使用的 LayerNorm。
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x,
        mask=None,
        key_padding_mask=None,
    ):
        # 1. 多头自注意力：查询、键、值均由当前输入 x 经不同投影得到。
        attn_output, _ = self.self_attn(
            x, 
            x, 
            x, 
            mask=mask, 
            key_padding_mask=key_padding_mask
        ) # {output, weights}
        # 2. 注意力输出 Dropout、残差相加、归一化。
        x = self.norm1(x + self.dropout1(attn_output))
        # 3. 逐位置前馈网络。 
        ffn_output = self.feed_forward(x)

        # 4. FFN 输出 Dropout、残差相加、归一化。
        x = self.norm2(x + self.dropout2(ffn_output))
        return x


class TransformerDecoderLayer(nn.Module):
    """采用 Post-LN 结构的单个 Decoder 层。

    依次执行：
        掩码自注意力、交叉注意力、逐位置前馈网络。

    每段计算之后，执行输出 Dropout、残差相加和 LayerNorm。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 1. 目标侧自注意力。
        # 查询、键和值均来自当前目标侧输入。
        self.self_attn = MultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 2. 交叉注意力。
        # 查询来自目标侧，键和值来自 Encoder 最终输出。
        self.cross_attn = MultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 3. 逐位置前馈网络。
        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
        )

        # 4. 三个子层输出后的 Dropout。
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

        # 5. 三个子层各自使用的 LayerNorm。
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        # 1. 目标侧自注意力。
        # 三个输入都来自当前 tgt，因果掩码阻止读取未来位置。
        attn_output, _ = self.self_attn(
            tgt,
            tgt,
            tgt,
            mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
        )

        # 对分支输出执行 Dropout，再加回本段输入，最后归一化。
        tgt = self.norm1(tgt + self.dropout1(attn_output))

        # 2. 交叉注意力。
        # 查询来自更新后的目标侧表示，键和值来自 Encoder 输出。
        cross_output, _ = self.cross_attn(
            tgt,
            memory,
            memory,
            mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )

        tgt = self.norm2(tgt + self.dropout2(cross_output))

        ffn_output = self.feed_forward(tgt)
        tgt = self.norm3(tgt + self.dropout3(ffn_output))
        return tgt

class TransformerEncoder(nn.Module):
    """将多个 Encoder 层按顺序堆叠。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        if num_layers <= 0:
            raise ValueError("num_layers 必须大于 0")

        self.layers = nn.ModuleList()

        for _ in range(num_layers):
            layer = TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            self.layers.append(layer)

    def forward(self, x, mask=None, key_padding_mask=None):
        # 依次调用各层，最后返回更新后的 x。
        for layer in self.layers:
            x = layer(x, mask=mask, key_padding_mask=key_padding_mask)
        return x

class TransformerDecoder(nn.Module):
    """将多个 Decoder 层按顺序堆叠。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        if num_layers <= 0:
            raise ValueError("num_layers 必须大于 0")

        self.layers = nn.ModuleList()

        for _ in range(num_layers):
            layer = TransformerDecoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            self.layers.append(layer)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        # 每层更新目标侧表示，并读取同一份 Encoder 输出。
        for layer in self.layers:
            tgt = layer(
                tgt,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        return tgt

class Transformer(nn.Module):
    """连接 Encoder 和 Decoder，处理源侧与目标侧表示。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_encoder_layers,
            dropout=dropout,
        )

        self.decoder = TransformerDecoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_decoder_layers,
            dropout=dropout,
        )

    def forward(
        self,
        src,
        tgt,
        src_mask=None,
        tgt_mask=None,
        memory_mask=None,
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
    ):
        # 1. 编码源序列，得到供 Decoder 读取的 memory。
        memory = self.encoder(
            src,
            mask=src_mask,
            key_padding_mask=src_key_padding_mask,
        )

        # 2. 解码目标序列。memory 保留源序列的位置，因此复用源侧填充掩码。
        output = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        return output