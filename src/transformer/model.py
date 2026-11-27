"""连接词嵌入、位置编码、Transformer 主体与词表投影。"""

from torch import nn

from .modules.embeddings import TokenEmbedding, PositionalEncoding
from .modules.transformer import Transformer
from .functional import make_causal_mask, make_padding_mask


class Seq2SeqTransformer(nn.Module):
    """将源侧、目标侧 token 编号转换为目标词表预测分数。

    符号：
        B：批大小。
        S：源序列长度。
        T：目标输入序列长度。
        V_tgt：目标词表大小。

    输入：
        src_ids: [B, S] 的整数 token 编号。
        tgt_ids: [B, T] 的整数 token 编号。

    输出：
        logits: [B, T, V_tgt] 的词表预测分数。
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        max_len: int,
        src_pad_id: int = 0,
        tgt_pad_id: int = 0,
        dropout: float = 0.1,
        share_embeddings: bool = False,
    ):
        super().__init__()

        # 保存 PAD 编号，供 forward 构造填充掩码。
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id

        # 1. 两侧各自的词嵌入。
        self.src_embedding = TokenEmbedding(
            vocab_size=src_vocab_size,
            d_model=d_model,
            pad_id=src_pad_id,
        )

        self.tgt_embedding = TokenEmbedding(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            pad_id=tgt_pad_id,
        )

        # 2. 两侧各自的位置编码及输入 Dropout。
        self.src_position = PositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        self.tgt_position = PositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        # 3. 已完成的 Encoder–Decoder 主体。
        self.transformer = Transformer(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout,
        )

        # 4. 将每个目标位置的表示映射为词表预测分数。
        self.output_projection = nn.Linear(
            d_model,
            tgt_vocab_size,
        )

        # 使用英德共享词表时，按论文共享两侧 Embedding 与输出投影权重。
        # 三处引用同一个 Parameter，反向传播会把各处梯度累积到这份参数。
        if share_embeddings:
            if src_vocab_size != tgt_vocab_size or src_pad_id != tgt_pad_id:
                raise ValueError("共享 Embedding 需要相同的词表大小和 PAD 编号")
            self.tgt_embedding.embedding.weight = self.src_embedding.embedding.weight
            self.output_projection.weight = self.src_embedding.embedding.weight

    def forward(self, src_ids, tgt_ids):
        # 1. 根据两侧 token 编号，构造填充掩码。
        # 源侧填充掩码：[B, S]
        src_padding_mask = make_padding_mask(
            token_ids=src_ids,
            pad_id=self.src_pad_id,
        )

        # 目标侧填充掩码：[B, T]
        tgt_padding_mask = make_padding_mask(
            token_ids=tgt_ids,
            pad_id=self.tgt_pad_id,
        )

        # 2. 根据目标输入长度，构造因果掩码。
        # [T, T]，True 表示禁止关注未来位置。
        tgt_mask = make_causal_mask(
            seq_len=tgt_ids.size(1),
            device=tgt_ids.device,
        )

        # 3. 源侧执行词嵌入，再加位置编码。
        # [B, S] -> [B, S, d_model]
        src = self.src_embedding(src_ids)
        src = self.src_position(src)

        # 4. 目标侧执行词嵌入，再加位置编码。
        # [B, T] -> [B, T, d_model]
        tgt = self.tgt_embedding(tgt_ids)
        tgt = self.tgt_position(tgt)

        # 5. 将两侧表示和掩码传给 Transformer 主体。
        # [B, S, d_model], [B, T, d_model], [B, S], [B, T], [T, T] -> [B, T, d_model]
        output = self.transformer(
            src=src,
            tgt=tgt,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            tgt_mask=tgt_mask,
        )

        # 6. 将主体输出传给词表投影，返回 logits。
        # [B, T, d_model] -> [B, T, V_tgt]
        logits = self.output_projection(output)

        return logits
