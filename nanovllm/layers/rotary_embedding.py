"""
RotaryEmbedding（RoPE）—— 旋转位置编码。

== 背景知识：为什么需要位置编码？ ==

Transformer 的自注意力机制本身是"位置无关"的 —— 打乱输入 token 的顺序，
输出的注意力权重不会改变。但自然语言是有序的（"我爱你" ≠ "你爱我"），
所以需要位置编码告诉模型每个 token 在序列中的位置。

== RoPE 如何工作？ ==

RoPE 不是把位置信息"加到"嵌入向量上（如绝对位置编码），
而是通过**旋转矩阵**将位置信息"编码到" Q 和 K 向量中。

核心思想：将 Q（或 K）向量看作一组二维坐标，对每对坐标施加旋转变换：
    [q1', q2'] = [q1*cos(θ) - q2*sin(θ), q2*cos(θ) + q1*sin(θ)]

其中旋转角度 θ = position × frequency：
    frequency_i = 1 / (base^(2i/dim))
    - base: 通常是 10000
    - i: 维度索引（0, 1, 2, ...）
    - dim: 头的维度

不同维度使用不同的频率：低维度用高频（捕捉局部位置关系），
高维度用低频（捕捉远距离位置关系）。

RoPE 的优势：
1. **相对位置编码**：两个 token 的注意力分数只取决于它们的相对位置
2. **支持任意长度**：不像学习的位置编码，RoPE 可以推广到任意序列长度
3. **递减性**：距离越远的 token 对之间的注意力权重自然衰减
"""

from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    应用旋转位置编码到 Q 或 K 向量。

    将向量分成两半，施加二维旋转变换：
        x1' = x1 * cos - x2 * sin
        x2' = x2 * cos + x1 * sin

    Args:
        x: [N, num_heads, head_dim] 的 Q 或 K 张量
        cos: [N, 1, head_dim/2] 的余弦值
        sin: [N, 1, head_dim/2] 的正弦值

    Returns:
        旋转后的张量，形状不变
    """
    # 将向量的最后一维分成前后两半
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    # 施加旋转变换
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    # 拼接回原始形状并转回原精度
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """
    旋转位置编码模块。

    在初始化时预计算所有位置的 cos/sin 值（缓存起来），
    前向传播时只需查表即可。
    """

    def __init__(
        self,
        head_size: int,                 # 每个注意力头的维度
        rotary_dim: int,                # 应用旋转编码的维度（通常等于 head_size）
        max_position_embeddings: int,   # 最大支持的序列长度
        base: float,                    # 频率基数（通常是 10000 或 1000000）
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size    # 本实现要求对所有维度都应用旋转编码

        # 计算频率向量：freq_i = 1 / (base^(2i/dim))
        # 每对维度（2i, 2i+1）共享同一个频率
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))

        # 计算所有位置的频率角度：theta[pos, i] = pos * freq_i
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)   # [max_pos, dim/2]

        # 预计算 cos 和 sin 值
        cos = freqs.cos()    # [max_pos, dim/2]
        sin = freqs.sin()    # [max_pos, dim/2]

        # 拼接 cos 和 sin，并增加一个维度给 num_heads 广播
        # cache 形状：[max_pos, 1, dim]（前半是 cos，后半是 sin）
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile    # 编译优化
    def forward(
        self,
        positions: torch.Tensor,     # [N] 每个 token 的位置索引
        query: torch.Tensor,         # [N, num_heads, head_dim] Q 张量
        key: torch.Tensor,           # [N, num_kv_heads, head_dim] K 张量
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        对 Q 和 K 应用旋转位置编码。

        Args:
            positions: 每个 token 的位置索引
            query: Q 张量
            key: K 张量

        Returns:
            (rotated_query, rotated_key)
        """
        # 根据位置索引查表，取出对应的 cos/sin 值
        cos_sin = self.cos_sin_cache[positions]    # [N, 1, dim]
        cos, sin = cos_sin.chunk(2, dim=-1)        # 各 [N, 1, dim/2]

        # 分别对 Q 和 K 施加旋转变换
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)    # 缓存单例：确保全局只创建一个 RoPE 实例（节省显存）
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    """
    获取 RoPE 实例（全局单例）。

    @lru_cache(1) 保证相同参数只创建一个实例。
    多层 Transformer 的所有 Attention 共享同一个 RoPE。
    """
    assert rope_scaling is None    # 本实现暂不支持 rope_scaling
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
