"""
Attention 层 —— 注意力计算 + KV Cache 读写。

本模块包含三个核心组件：

1. **Triton Kernel（store_kvcache_kernel）**：
   使用 Triton 编写的 GPU 内核，将 Q/K/V 投影后的 K 和 V 向量
   高效地写入 PagedAttention 的 KV Cache 中。

2. **store_kvcache 函数**：
   Triton Kernel 的 Python 包装，处理参数校验和 kernel launch。

3. **Attention 模块**：
   封装了 prefill 和 decode 两种注意力计算模式：
   - Prefill：使用 flash_attn_varlen_func（支持变长序列的 Flash Attention）
   - Decode：使用 flash_attn_with_kvcache（从 PagedAttention KV Cache 中读取）

== 关键概念：Flash Attention ==

Flash Attention 是一种高效的注意力计算算法：
- 传统注意力需要 O(n²) 的显存（存储完整注意力矩阵）
- Flash Attention 通过 "tiling"（分块计算）将显存降到 O(n)
- 速度也更快（减少 GPU 高带宽内存 HBM 的访问次数）

== 关键概念：slot_mapping ==

slot_mapping 是 PagedAttention 的核心概念：
- 它是一个整数数组，长度等于本次输入的 token 数
- 每个元素表示对应 token 的 KV 向量应写入 KV Cache 的哪个 "slot"
- slot = block_id * block_size + block 内偏移
- 通过 slot_mapping，不同序列的 KV 数据可以分散存储在不连续的物理 block 中
"""

import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,             # Key 张量的基地址
    key_stride,          # Key 张量在第 0 维的步长（字节跨度）
    value_ptr,           # Value 张量的基地址
    value_stride,        # Value 张量在第 0 维的步长
    k_cache_ptr,         # K Cache 的基地址
    v_cache_ptr,         # V Cache 的基地址
    slot_mapping_ptr,    # slot 映射数组的基地址
    D: tl.constexpr,     # 每个 token 的 KV 向量总维度（num_heads × head_dim）
):
    """
    Triton GPU 内核：将 Key/Value 张量写入 KV Cache 的指定位置。

    每个 Triton 程序实例（program）处理一个 token：
    1. 从 slot_mapping 读取该 token 的目标 slot
    2. 从 Key/Value 张量读取该 token 的 KV 向量
    3. 写入 KV Cache 的对应 slot 位置

    并行度：N 个 token 启动 N 个 program 同时执行
    """
    idx = tl.program_id(0)    # 当前 program 的 ID（对应第 idx 个 token）

    # 读取该 token 应写入的 slot 位置
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return    # slot == -1 表示 padding（CUDA Graph 中超出实际 batch size 的部分）

    # 计算 Key 和 Value 的读取偏移（一次性读取整个 KV 向量）
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)

    # 从 Key/Value 张量读取数据
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)

    # 写入 KV Cache 的对应 slot
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """
    将 Key/Value 写入 KV Cache（Triton Kernel 的 Python 包装）。

    Args:
        key: [N, num_heads, head_dim] 的 Key 张量
        value: [N, num_heads, head_dim] 的 Value 张量
        k_cache: [num_blocks * block_size, num_heads * head_dim] 的 K Cache
        v_cache: 同上，V Cache
        slot_mapping: [N] 的 int32 数组，每个元素是对应 token 的写入位置
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim    # 展平后的 KV 向量维度

    # 校验内存布局（Triton 需要连续的内存访问模式）
    assert key.stride(-1) == 1 and value.stride(-1) == 1          # 最内层维度连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim   # heads 维度步长正确
    assert k_cache.stride(1) == D and v_cache.stride(1) == D          # cache 的步长正确
    assert slot_mapping.numel() == N

    # 启动 Triton kernel：N 个 program 并行处理 N 个 token
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    """
    注意力计算模块。

    根据当前是 prefill 还是 decode 阶段，选择不同的计算方式：
    - Prefill：使用 flash_attn_varlen_func（处理变长打包输入）
    - Decode：使用 flash_attn_with_kvcache（从 PagedAttention block 中读取 KV）

    Attributes:
        k_cache, v_cache: KV Cache 的引用（由 ModelRunner.allocate_kv_cache 绑定）
    """

    def __init__(
        self,
        num_heads,       # Q 的注意力头数（TP 切分后的）
        head_dim,        # 每个头的维度
        scale,           # 注意力缩放因子（通常是 1/√head_dim）
        num_kv_heads,    # KV 的注意力头数（GQA 中可能 < num_heads）
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # KV Cache 占位符，后续由 ModelRunner 绑定到实际的 cache 张量
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """
        执行注意力计算。

        Args:
            q: [N, num_heads, head_dim] Query 张量
            k: [N, num_kv_heads, head_dim] Key 张量
            v: [N, num_kv_heads, head_dim] Value 张量

        Returns:
            o: 注意力输出张量
        """
        context = get_context()    # 获取当前批次的元信息
        k_cache, v_cache = self.k_cache, self.v_cache

        # 将新计算的 K/V 写入 KV Cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # ========== Prefill 阶段 ==========
            if context.block_tables is not None:
                # 有 Prefix Cache 命中：Q 只包含未缓存的 token，
                # 但 K/V 需要从 KV Cache 中读取完整序列（包括缓存的部分）
                k, v = k_cache, v_cache
            # 使用变长 Flash Attention：支持不同序列有不同长度
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:
            # ========== Decode 阶段 ==========
            # 每个序列只有 1 个新的 Q token，但需要 attend 到所有之前的 KV
            # 通过 block_table 索引 PagedAttention 的物理 block
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables,
                                        softmax_scale=self.scale, causal=True)
        return o
