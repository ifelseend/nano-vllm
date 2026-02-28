"""
激活函数层 —— SiLU + Gate 的融合实现。

在现代 LLM 的 FFN（前馈网络）中，广泛使用 GLU（Gated Linear Unit）变体：
    output = SiLU(gate) × up

其中：
- gate 和 up 是同一个输入经过两个不同线性层的结果（在本实现中合并为一个矩阵）
- SiLU(x) = x × sigmoid(x)，是一种平滑的激活函数（也叫 Swish）
- × 是逐元素相乘

本实现将 gate 和 up 沿最后一维拼接在一起传入，在 forward 中拆分。
使用 @torch.compile 装饰器让 PyTorch 自动将 SiLU 和乘法融合为一个高效的 CUDA kernel。
"""

import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """SiLU 激活函数 + Gate 乘法的融合模块。"""

    def __init__(self):
        super().__init__()

    @torch.compile    # PyTorch 2.0+ 的编译优化：自动融合算子
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向计算：SiLU(gate) * up

        Args:
            x: [batch, 2 * intermediate_size] 的张量
               前半部分是 gate，后半部分是 up

        Returns:
            [batch, intermediate_size] 的张量
        """
        x, y = x.chunk(2, -1)    # 沿最后一维拆成两半：x=gate, y=up
        return F.silu(x) * y     # SiLU(gate) × up
