'''
注意力核心计算
掩码构造（True 表示遮蔽）
'''

import math
import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    query, 
    key, 
    value, 
    mask=None, 
    key_padding_mask=None, 
    dropout=0.0,
    training=False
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
    # 1：查询与键做矩阵乘法，得到相关性分数。
    # 注意：需要交换 key 的最后两个维度（需知道pytorch如何处理多维矩阵乘法的（实际就是只看倒数两维））
    score = query @ key.transpose(-2, -1) # [B, Lq, Lk]

    # 2：将分数除以 Dk 的平方根。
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

    # 4. 应用注意力掩码
    if mask is not None:
        score = score.masked_fill(mask, float("-inf"))

    # 5. 沿键位置维度执行 Softmax，得到 weights。
    weights = torch.softmax(score, dim=-1) # [B, Lq, Lk]   


    # 6. 训练时对注意力权重执行 Dropout。
    weights = F.dropout(
        weights,
        p=dropout,
        training=training,
    )

    # 7：使用 weights 对 value 加权求和，得到 output。
    output = weights @ value # [B, Lq, Dv]
    # 8：返回 output 和 weights。
    return output, weights

def make_causal_mask(seq_len, device=None):
    """构造因果掩码，形状为 [seq_len, seq_len]。

    主对角线上方为 True，不包含主对角线本身，屏蔽未来位置。
    主对角线及其下方为 False，允许关注自己和过去位置。
    """
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    mask = torch.triu(mask, diagonal=1) # 主对角线上方True
    return mask

def make_padding_mask(token_ids, pad_id):
    """标记 PAD 位置，返回 [B, L] 的布尔张量。

    token_ids: [B, L] 的 token 编号张量。
    pad_id: PAD 的编号。
    """
    return token_ids == pad_id