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

