"""
全局配置（Config）—— 推理引擎的各项参数配置。

Config 集中管理了推理引擎的所有可配置项，包括：
- 模型路径和硬件参数（GPU 数量、显存利用率等）
- 调度参数（最大 batch token 数、最大并发序列数）
- KV Cache 参数（block 大小、block 数量）
- 优化开关（是否启用 CUDA Graph 等）
"""

import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    """推理引擎的全局配置，使用 dataclass 自动生成 __init__ 等方法。"""

    # ========== 必填参数 ==========
    model: str  # 模型路径（本地目录，包含 HuggingFace 格式的模型文件）

    # ========== 调度相关参数 ==========
    max_num_batched_tokens: int = 16384
    # 一次 prefill（预填充）批次中最多处理的 token 总数。
    # 例如：如果有 4 个长度为 4096 的 prompt，刚好 16384 个 token。
    # 这个参数限制了单次 prefill 的计算量，防止 OOM（显存不足）。

    max_num_seqs: int = 512
    # 最大并发序列数，即同时处理的请求数上限。
    # 在 decode 阶段，每个序列每步只生成一个 token，所以 batch size = max_num_seqs。

    max_model_len: int = 4096
    # 单个序列的最大长度（prompt + 生成的 token 总和）。
    # 会自动与模型的 max_position_embeddings 取较小值。

    # ========== 硬件相关参数 ==========
    gpu_memory_utilization: float = 0.9
    # GPU 显存使用率上限（0~1 之间）。
    # 推理引擎会根据这个比例计算可用于 KV Cache 的显存大小。
    # 例如 0.9 表示最多使用 90% 的显存。

    tensor_parallel_size: int = 1
    # 张量并行度，即使用几块 GPU 进行并行推理。
    # 1 = 单 GPU，2 = 两块 GPU 并行，以此类推。
    # 张量并行会将模型的权重矩阵按维度切分到多块 GPU 上。

    enforce_eager: bool = False
    # 是否强制使用 eager mode（即禁用 CUDA Graph）。
    # CUDA Graph 可以加速 decode 阶段，但调试时建议设为 True 禁用。
    # True = 不使用 CUDA Graph（方便调试），False = 使用 CUDA Graph（更快）

    # ========== 内部参数（由引擎自动设置） ==========
    hf_config: AutoConfig | None = None
    # HuggingFace 的模型配置，由 __post_init__ 自动加载。
    # 包含模型的超参数：隐藏层大小、注意力头数、层数等。

    eos: int = -1
    # EOS（End Of Sequence）token 的 ID，由 LLMEngine 初始化时设置。
    # 用于判断生成是否结束。

    kvcache_block_size: int = 256
    # KV Cache 的 block 大小（每个 block 容纳多少个 token 的 KV 向量）。
    # PagedAttention 将 KV Cache 分成固定大小的 block 进行管理，
    # 类似操作系统的内存分页。block 越大，管理开销越小但浪费越多。

    num_kvcache_blocks: int = -1
    # KV Cache 的 block 总数。-1 表示由引擎根据可用显存自动计算。
    # 在 ModelRunner.allocate_kv_cache() 中设置实际值。

    def __post_init__(self):
        """dataclass 初始化后自动执行的校验和设置。"""
        # 校验模型路径是否存在
        assert os.path.isdir(self.model)
        # block_size 必须是 256 的倍数（对齐要求）
        assert self.kvcache_block_size % 256 == 0
        # 张量并行度必须在 1~8 之间
        assert 1 <= self.tensor_parallel_size <= 8

        # 自动加载 HuggingFace 模型配置文件（config.json）
        self.hf_config = AutoConfig.from_pretrained(self.model)

        # 取模型支持的最大位置编码和配置的 max_model_len 的较小值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

        # max_num_batched_tokens 至少要能容纳一个完整序列
        assert self.max_num_batched_tokens >= self.max_model_len
