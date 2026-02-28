"""
RMSNorm（Root Mean Square Normalization）—— 均方根归一化层。

== 背景知识：为什么用 RMSNorm 而不是 LayerNorm？ ==

LayerNorm 的计算：
    y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias

RMSNorm 的计算（简化版）：
    y = x / sqrt(mean(x²) + eps) * weight

区别：
1. RMSNorm **不减均值**（no mean centering）
2. RMSNorm **没有偏置**（no bias）
3. 因此计算量更小，速度更快

在实践中发现 RMSNorm 与 LayerNorm 效果相当，但速度更快，
所以现代 LLM（LLaMA、Qwen 等）普遍采用 RMSNorm。

== 残差连接融合（Fused Add + RMSNorm）==

Transformer 每一层都有残差连接：
    hidden = hidden + residual    # 残差加法
    hidden = RMSNorm(hidden)      # 归一化

如果分开做，需要两次读写 hidden（显存带宽密集操作）。
将两者融合（add_rms_forward），只需一次读写，显著减少显存带宽压力。
"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """
    RMSNorm 归一化层。

    支持两种调用模式：
    1. rms_forward(x): 普通 RMSNorm
    2. add_rms_forward(x, residual): 融合残差加法 + RMSNorm（更高效）
    """

    def __init__(
        self,
        hidden_size: int,      # 隐藏层维度
        eps: float = 1e-6,     # 防止除以 0 的极小值
    ) -> None:
        super().__init__()
        self.eps = eps
        # weight 参数（也叫 gamma），初始化为全 1
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile    # 编译优化：融合多个算子
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        普通 RMSNorm 前向。

        计算过程：
        1. 将输入转为 float32（避免半精度计算的数值溢出）
        2. 计算均方值：mean(x²)
        3. 计算归一化系数：1 / sqrt(mean(x²) + eps)
        4. 应用归一化并乘以 weight
        5. 转回原始精度
        """
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)     # 计算每个位置的均方值
        x.mul_(torch.rsqrt(var + self.eps))            # x = x / sqrt(var + eps)
        x = x.to(orig_dtype).mul_(self.weight)         # 转回原精度并乘以 weight
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        融合残差加法 + RMSNorm（Add + RMSNorm Fusion）。

        计算过程：
        1. x = x + residual（残差加法）
        2. residual_out = x（保存残差用于下一层）
        3. x = RMSNorm(x)

        为什么要融合？
        - 分开做需要两次遍历 x（一次加法，一次归一化），各读写一次
        - 融合后只需要一次遍历，减少一半的显存读写

        Returns:
            (normalized_x, new_residual)
        """
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())    # 残差加法（float32 精度）
        residual = x.to(orig_dtype)              # 保存新的残差（转回原精度）
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        统一的前向入口：
        - 如果 residual 为 None，做普通 RMSNorm
        - 如果提供了 residual，做融合的 Add + RMSNorm
        """
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
