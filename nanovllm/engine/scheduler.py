"""
Scheduler（调度器）—— 决定每一步推理执行哪些序列。

== 背景知识：Prefill 与 Decode ==

LLM 推理分为两个阶段：
1. Prefill（预填充）：处理用户输入的 prompt。一次性处理所有 prompt token，
   计算它们的 KV Cache。这是计算密集型（compute-bound）的。
2. Decode（解码）：逐个生成 token。每步只输入上一步生成的 1 个 token，
   但需要读取所有之前的 KV Cache。这是内存带宽密集型（memory-bound）的。

== Continuous Batching（持续批处理）==

传统的 static batching 必须等一批请求全部完成后才能处理下一批，效率低。
Continuous Batching 允许：
- 正在 decode 的序列和新到达的 prefill 请求可以交替执行
- 完成的序列立即释放资源，新请求立即开始处理
- 大幅提高 GPU 利用率

== 调度策略 ==

本调度器采用 "Prefill 优先" 策略：
- 如果有等待中的新请求，优先执行 prefill（处理新 prompt）
- 只有当没有新请求时，才执行 decode（继续生成）
- 当 KV Cache 不足时，会"抢占"正在生成的序列，释放其 block

== 抢占（Preemption）==

当 KV Cache block 不够用时（通常是因为并发序列太多），
调度器会暂停最后加入的序列，释放其 KV Cache，将其退回等待队列。
被抢占的序列后续需要重新 prefill。
"""

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    """
    推理调度器，负责：
    1. 维护 waiting（等待）和 running（运行）两个队列
    2. 决定每步推理执行哪些序列（schedule）
    3. 管理 KV Cache block 的分配（通过 BlockManager）
    4. 处理生成结果（postprocess）
    """

    def __init__(self, config: Config):
        """
        初始化调度器。

        Args:
            config: 全局配置对象
        """
        self.max_num_seqs = config.max_num_seqs                # 最大并发序列数
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 单次 prefill 最大 token 数
        self.eos = config.eos                                  # EOS token ID
        # 创建 BlockManager 来管理 KV Cache block
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()    # 等待队列：新到达的、尚未 prefill 的序列
        self.running: deque[Sequence] = deque()    # 运行队列：已 prefill、正在 decode 的序列

    def is_finished(self):
        """判断是否所有序列都已完成（两个队列都为空）。"""
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        """将新序列加入等待队列。"""
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """
        调度函数 —— 每步推理前调用，决定本步执行哪些序列。

        返回值：
            (scheduled_seqs, is_prefill)
            - scheduled_seqs: 本步要执行的序列列表
            - is_prefill: 是否是 prefill 阶段
                - True = 处理新 prompt（可能包含多个序列）
                - False = decode 阶段（为已有序列生成下一个 token）

        调度策略：
        1. 首先尝试 Prefill：从 waiting 队列取序列，直到：
           - waiting 为空，或
           - 达到 max_num_seqs 上限，或
           - token 总数超过 max_num_batched_tokens，或
           - 没有足够的 KV Cache block
        2. 如果没有需要 prefill 的序列，执行 Decode：
           - 从 running 队列取序列
           - 如果 KV Cache 不足，抢占最后加入的序列
        """
        # ==============================
        # 阶段 1：尝试 Prefill 调度
        # ==============================
        scheduled_seqs = []
        num_seqs = 0             # 已调度的序列数
        num_batched_tokens = 0   # 已调度的 token 总数

        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]   # 查看队首序列（但不取出）

            # 检查约束条件：
            # 1. 加入这个序列后 token 数是否超过上限
            # 2. 是否有足够的空闲 block 来存储这个序列的 KV Cache
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break    # 资源不足，停止调度

            num_seqs += 1
            self.block_manager.allocate(seq)    # 为序列分配 KV Cache block（含 Prefix Cache）

            # 实际需要计算的 token 数 = 总 token 数 - 缓存命中的 token 数
            num_batched_tokens += len(seq) - seq.num_cached_tokens

            seq.status = SequenceStatus.RUNNING    # 状态改为"运行中"
            self.waiting.popleft()                 # 从等待队列取出
            self.running.append(seq)               # 加入运行队列
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True    # 有序列需要 prefill

        # ==============================
        # 阶段 2：Decode 调度
        # ==============================
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()    # 取出 running 队首序列

            # 检查是否有足够的 block 追加新 token 的 KV
            while not self.block_manager.can_append(seq):
                # KV Cache 不足！需要抢占其他序列来释放 block
                if self.running:
                    # 抢占 running 队列最后加入的序列（最晚到达的优先被抢占）
                    self.preempt(self.running.pop())
                else:
                    # 如果 running 队列为空（连自己都容不下），抢占自己
                    self.preempt(seq)
                    break
            else:
                # while 正常完成（KV Cache 足够），调度该序列
                num_seqs += 1
                self.block_manager.may_append(seq)     # 处理可能的 block 追加
                scheduled_seqs.append(seq)

        assert scheduled_seqs    # 至少应该有一个序列被调度
        # 将已调度的序列放回 running 队列头部（保持顺序）
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False    # decode 阶段

    def preempt(self, seq: Sequence):
        """
        抢占一个正在运行的序列：释放其 KV Cache block，将其退回等待队列。

        被抢占的序列下次被调度时需要重新 prefill（因为 KV Cache 已被释放）。

        Args:
            seq: 要抢占的序列
        """
        seq.status = SequenceStatus.WAITING         # 状态改回"等待"
        self.block_manager.deallocate(seq)           # 释放其所有 KV Cache block
        self.waiting.appendleft(seq)                 # 插入等待队列头部（优先重新调度）

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """
        后处理：将模型生成的 token 追加到序列，并检查是否完成。

        对每个序列：
        1. 将新生成的 token_id 追加到序列的 token_ids 中
        2. 检查终止条件：
           a. 生成了 EOS token（且 ignore_eos=False）
           b. 达到 max_tokens 上限
        3. 如果满足终止条件，标记序列为 FINISHED 并释放 KV Cache

        Args:
            seqs: 本步执行的序列列表
            token_ids: 模型为每个序列生成的 token ID
        """
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)    # 追加新 token

            # 检查是否应该结束生成
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED       # 标记完成
                self.block_manager.deallocate(seq)         # 释放 KV Cache block
                self.running.remove(seq)                   # 从运行队列移除
