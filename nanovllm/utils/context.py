"""
全局推理上下文（Context）—— 存储当前推理步骤的元信息。

== 为什么需要全局上下文？ ==

在推理过程中，注意力层（Attention）需要知道很多元信息：
- 当前是 prefill 还是 decode？
- 每个序列的长度是多少？（cu_seqlens_q / cu_seqlens_k）
- 新 token 的 KV 应写入 Cache 的哪个位置？（slot_mapping）
- 每个序列的 KV Cache 存储在哪些物理 block 中？（block_tables）

这些信息在 ModelRunner 中准备好，但需要传递到深层的 Attention 模块。
如果通过函数参数层层传递，需要修改每一层的接口，非常繁琐。

解决方案：使用一个全局的 Context 对象。
ModelRunner 在执行前设置 Context，Attention 层直接读取。
执行完毕后重置 Context。

这类似于 Web 框架中的 "请求上下文"（Request Context）模式。
"""

from dataclasses import dataclass
import torch


@dataclass
class Context:
    """
    全局推理上下文，存储当前推理步骤的所有元信息。

    Attributes:
        is_prefill: 当前是否处于 prefill 阶段（True=prefill, False=decode）

        -- 以下字段主要用于 prefill 阶段 --
        cu_seqlens_q: Q 的累积序列长度。形状 [batch+1]，例如 [0, 4, 11, 14]
                      表示 3 个序列的 Q 长度分别为 4, 7, 3
        cu_seqlens_k: K 的累积序列长度。通常等于 cu_seqlens_q，
                      但 prefix cache 时 K 长度大于 Q 长度（因为缓存部分只有 KV 没有 Q）
        max_seqlen_q: 批次中最长的 Q 序列长度（Flash Attention 需要）
        max_seqlen_k: 批次中最长的 K 序列长度

        -- 以下字段用于 prefill 和 decode --
        slot_mapping: 每个输入 token 在 KV Cache 中的写入位置
                      slot = block_id * block_size + offset
        context_lens: [batch_size] 每个序列的总长度（decode 阶段使用）
        block_tables: [batch_size, max_num_blocks] 每个序列的物理 block 映射表
    """

    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None


# 全局唯一的 Context 实例
_context = Context()


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
):
    """
    设置全局上下文（在每次模型前向传播前由 ModelRunner 调用）。

    将当前推理步骤的所有元信息写入全局 Context 对象。
    """
    global _context
    _context.is_prefill = is_prefill
    _context.cu_seqlens_q = cu_seqlens_q
    _context.cu_seqlens_k = cu_seqlens_k
    _context.max_seqlen_q = max_seqlen_q
    _context.max_seqlen_k = max_seqlen_k
    _context.slot_mapping = slot_mapping
    _context.context_lens = context_lens
    _context.block_tables = block_tables


def get_context():
    """获取全局上下文（由 Attention 层和 LM Head 层调用）。"""
    return _context


def reset_context():
    """重置全局上下文（在每次模型前向传播后调用，清理状态）。"""
    set_context(False)
