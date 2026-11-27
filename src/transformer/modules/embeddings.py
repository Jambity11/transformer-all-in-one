import math

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """
    将整数 token 编号映射为向量表示。
    维护一个 [vocab_size, d_model] 的表
    """

    def __init__(self, vocab_size: int, d_model: int, pad_id=None):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_id, # padding 在词表第几行
        )
        self.scale = math.sqrt(d_model)

    def forward(self, token_ids):
        '''token_ids 可以是张量存储多个句子'''
        return self.embedding(token_ids) * self.scale
    

class PositionalEncoding(nn.Module):
    """将正弦位置编码加到 token 表示上。"""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()

        # 1. 生成位置索引与偶数特征索引。
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1) # [max_len] -> [max_len, 1]
        even_dims = torch.arange(0, d_model, 2, dtype=torch.float32) # [0, 2, 4, ...]

        # 2. 广播相除，算出每个位置、每对特征使用的角度。
        scales = 10000.0 ** (even_dims / d_model)
        angles = positions / scales # pos / (10000^(2i/model))

        # 3. 偶数列填正弦，奇数列填余弦。
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles[:, :d_model // 2]) # 兼容奇数维度的 d_model

        # 4. 加一个批次占位维度，保存为固定缓冲区。
        self.register_buffer("pe", pe.unsqueeze(0)) # [max_len, d_model] -> [1, max_len, d_model]
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        '''
        x [batch, len, d_model]
        '''
        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            raise ValueError("序列长度超过位置编码的 max_len")

        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)
