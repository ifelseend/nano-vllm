"""
Sequence（序列）—— 代表一条用户请求的完整生命周期。

在 LLM 推理中，一个"序列"就是一条完整的文本生成任务，包含：
- 用户输入的 prompt（提示词）
- 模型已经生成的 completion（回复）

每个 Sequence 对象跟踪以下信息：
1. token 序列（prompt tokens + 已生成的 completion tokens）
2. 当前状态（等待中 / 运行中 / 已完成）
3. KV Cache 的 block 映射表（block_table），记录该序列的 KV 数据存储在哪些物理 block 中
4. 采样参数（温度、最大生成长度等）

生命周期状态转换：
    WAITING（等待调度）→ RUNNING（正在生成） → FINISHED（生成完毕）
                         ↑                         ↓
                         └── 被抢占（preempt）←────┘
    当 KV Cache 不足时，正在运行的序列可能被"抢占"回到等待队列。
"""

from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """序列的三种状态。使用 Python Enum 枚举类型定义。"""
    WAITING = auto()   # 等待中：已加入队列但尚未开始 prefill
    RUNNING = auto()   # 运行中：正在进行 prefill 或 decode
    FINISHED = auto()  # 已完成：遇到 EOS 或达到最大长度


class Sequence:
    """
    表示一条推理请求的序列对象。

    关键概念：
    - block_size：KV Cache 的分块大小（默认 256 tokens/block）
    - block_table：一个列表，记录该序列占用的物理 block ID
      例如 block_table = [5, 12, 3] 表示该序列的 KV 数据
      分别存储在物理 block 5、12、3 中
    - num_cached_tokens：由 Prefix Cache 命中的 token 数量
      命中的部分不需要重新计算，直接复用已有的 KV Cache
    """

    block_size = 256          # 每个 block 容纳的 token 数（类变量，全局共享）
    counter = count()         # 全局自增计数器，用于给每个序列分配唯一 ID

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        """
        初始化一个序列。

        Args:
            token_ids: prompt 的 token ID 列表（由 tokenizer 编码得到）
            sampling_params: 采样参数（温度、最大生成长度等）
        """
        self.seq_id = next(Sequence.counter)     # 分配唯一序列 ID（全局自增）
        self.status = SequenceStatus.WAITING     # 初始状态为"等待"
        self.token_ids = copy(token_ids)         # 深拷贝 token 列表，避免修改原始数据
        self.last_token = token_ids[-1]          # 记录最后一个 token（decode 阶段的输入）
        self.num_tokens = len(self.token_ids)    # 当前总 token 数
        self.num_prompt_tokens = len(token_ids)  # prompt 的 token 数（固定不变）
        self.num_cached_tokens = 0               # Prefix Cache 命中的 token 数
        self.block_table = []                    # KV Cache block 映射表（物理 block ID 列表）

        # 从采样参数中提取需要的字段
        self.temperature = sampling_params.temperature  # 采样温度
        self.max_tokens = sampling_params.max_tokens    # 最大生成 token 数
        self.ignore_eos = sampling_params.ignore_eos    # 是否忽略 EOS

    def __len__(self):
        """返回当前序列的总 token 数（prompt + 已生成）。"""
        return self.num_tokens

    def __getitem__(self, key):
        """支持下标访问，如 seq[0] 或 seq[10:20]。"""
        return self.token_ids[key]

    @property
    def is_finished(self):
        """判断序列是否已完成生成。"""
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        """已生成的 completion token 数量 = 总 token 数 - prompt token 数。"""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        """获取 prompt 部分的 token ID 列表。"""
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        """获取 completion（已生成）部分的 token ID 列表。"""
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        """
        Prefix Cache 命中的 block 数量。
        一个 block 容纳 block_size 个 token，所以命中的 block 数 = 命中 token 数 / block_size。
        """
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        """
        该序列总共需要的 block 数量（向上取整）。
        例如：257 个 token，block_size=256，需要 2 个 block。
        """
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        """
        最后一个 block 中实际存储的 token 数量。
        最后一个 block 可能没有被填满，实际 token 数 = 总 token 数 - 前面所有完整 block 的 token 数。
        """
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """
        获取第 i 个 block 中包含的 token ID 列表。

        Args:
            i: block 索引（从 0 开始）

        Returns:
            该 block 对应的 token_ids 切片（最后一个 block 可能不满 block_size）
        """
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """
        追加一个新生成的 token（decode 阶段每步调用一次）。

        Args:
            token_id: 新生成的 token ID
        """
        self.token_ids.append(token_id)
        self.last_token = token_id    # 更新最后一个 token（下一步 decode 的输入）
        self.num_tokens += 1          # 总 token 数 +1

    def __getstate__(self):
        """
        自定义序列化（pickle）行为 —— 用于跨进程传输时减小数据量。

        在张量并行（Tensor Parallelism）场景下，rank 0 需要将序列信息
        通过共享内存传输给其他 rank。为了减少传输数据量：
        - 如果是 prefill 阶段（还没生成过 token），需要传输完整的 token_ids
        - 如果是 decode 阶段（已在生成中），只需要传输 last_token
          （因为其他 rank 只需要 last_token 作为输入）
        """
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    def __setstate__(self, state):
        """
        自定义反序列化行为 —— 与 __getstate__ 对应。

        根据 num_completion_tokens 判断是 prefill 还是 decode：
        - prefill (num_completion_tokens == 0): 恢复完整的 token_ids
        - decode (num_completion_tokens > 0): 只恢复 last_token
        """
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]
