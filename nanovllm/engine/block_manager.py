"""
BlockManager —— KV Cache 的分块内存管理器（PagedAttention 的核心）。

== 背景知识：为什么需要 PagedAttention？ ==

在 Transformer 模型中，每一层的注意力计算都需要用到之前所有 token 的 Key 和 Value
向量（合称 KV Cache）。随着序列变长，KV Cache 占用的显存不断增长。

传统做法是为每个序列预分配一段连续的显存用于存储 KV Cache。但这会导致：
1. 显存碎片：不同序列长度不同，释放后留下不规则的空闲区域
2. 显存浪费：需要按最大可能长度预分配，但大部分序列用不到那么长

PagedAttention 借鉴了操作系统的"虚拟内存分页"思想：
- 将 KV Cache 分成固定大小的 "block"（页），每个 block 存储 block_size 个 token 的 KV 向量
- 序列不需要连续的显存，通过 "block_table"（页表）映射到物理 block
- 按需分配：序列变长时才分配新的 block
- 灵活回收：序列结束后立即回收 block 供其他序列使用

== Prefix Caching（前缀缓存）==

很多请求共享相同的前缀（如系统提示词），Prefix Caching 利用这一点：
- 通过哈希算法（xxhash）计算每个 block 的内容指纹
- 如果新请求的某个 block 与之前的 block 内容完全相同，直接复用其 KV Cache
- 使用"链式哈希"：每个 block 的哈希值包含前一个 block 的哈希，
  确保只有前缀完全相同才认为匹配
"""

from collections import deque
import xxhash    # 高性能非加密哈希库，用于 Prefix Cache 的内容指纹
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """
    表示 KV Cache 中的一个物理 block（页）。

    类比操作系统：Block 就是一个物理内存页，存储固定数量 token 的 KV 向量。

    Attributes:
        block_id: 物理 block 编号（对应 KV Cache 张量中的第几个 block）
        ref_count: 引用计数。当多个序列共享同一个 block 时（Prefix Cache），
                   ref_count > 1。当 ref_count 降为 0 时，block 可以被回收。
        hash: 内容哈希值。用于 Prefix Cache 匹配。-1 表示未计算或非完整 block。
        token_ids: 该 block 存储的 token ID 列表（用于验证 Prefix Cache 是否真的匹配）。
    """

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0       # 初始引用计数为 0（空闲）
        self.hash = -1           # -1 表示哈希未知
        self.token_ids = []      # 存储的 token 内容

    def update(self, hash: int, token_ids: list[int]):
        """更新 block 的哈希和内容（block 被填满时调用）。"""
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """重置 block 状态（被重新分配时调用）。"""
        self.ref_count = 1       # 分配给新序列，引用计数设为 1
        self.hash = -1           # 哈希未知
        self.token_ids = []      # 清空内容


class BlockManager:
    """
    KV Cache 的分块内存管理器。

    管理所有物理 block 的分配和回收，支持 Prefix Caching。

    数据结构：
    - blocks: 所有物理 block 的列表（按 block_id 索引）
    - free_block_ids: 空闲 block ID 的队列（FIFO，优先复用最早释放的 block）
    - used_block_ids: 正在使用的 block ID 集合
    - hash_to_block_id: 哈希值到 block ID 的映射（Prefix Cache 查找表）
    """

    def __init__(self, num_blocks: int, block_size: int):
        """
        初始化 BlockManager。

        Args:
            num_blocks: KV Cache 的物理 block 总数（由可用显存决定）
            block_size: 每个 block 容纳的 token 数
        """
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]  # 创建所有物理 block
        self.hash_to_block_id: dict[int, int] = dict()    # Prefix Cache 查找表
        self.free_block_ids: deque[int] = deque(range(num_blocks))  # 初始时所有 block 都空闲
        self.used_block_ids: set[int] = set()              # 初始时无 block 在使用

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        计算一个 block 的内容哈希值（用于 Prefix Cache）。

        使用"链式哈希"：将前一个 block 的哈希作为前缀，与当前 block 的 token 内容
        一起计算哈希。这样保证只有当所有前缀 block 内容都相同时，哈希才会匹配。

        Args:
            token_ids: 当前 block 的 token 内容
            prefix: 前一个 block 的哈希值（-1 表示这是第一个 block）

        Returns:
            64 位整数哈希值
        """
        h = xxhash.xxh64()
        if prefix != -1:
            # 将前缀哈希值编码为 8 字节（小端序）加入哈希计算
            h.update(prefix.to_bytes(8, "little"))
        # 将 token_ids 转为 numpy 数组的二进制表示加入哈希计算
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        """
        分配一个物理 block（内部方法）。

        将 block 从空闲列表移到已使用集合，并重置 block 状态。

        Args:
            block_id: 要分配的 block ID

        Returns:
            分配的 Block 对象
        """
        block = self.blocks[block_id]
        assert block.ref_count == 0    # 确保 block 确实是空闲的
        block.reset()                  # 重置状态（ref_count 设为 1）
        self.free_block_ids.remove(block_id)   # 从空闲列表移除
        self.used_block_ids.add(block_id)      # 加入已使用集合
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        """
        回收一个物理 block（内部方法）。

        将 block 从已使用集合移回空闲列表。
        注意：此时 block 的哈希和内容仍然保留，可以被 Prefix Cache 复用。

        Args:
            block_id: 要回收的 block ID
        """
        assert self.blocks[block_id].ref_count == 0   # 确保没有序列在引用
        self.used_block_ids.remove(block_id)           # 从已使用移除
        self.free_block_ids.append(block_id)           # 加入空闲列表尾部

    def can_allocate(self, seq: Sequence) -> bool:
        """
        判断是否有足够的空闲 block 来容纳一个新序列。

        一个序列需要的 block 数 = ⌈总 token 数 / block_size⌉

        Args:
            seq: 要分配 block 的序列
        """
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        """
        为一个新序列分配 KV Cache block（prefill 阶段调用）。

        这是 Prefix Caching 的核心逻辑：
        1. 遍历序列的每个 block 位置
        2. 计算该 block 的链式哈希
        3. 查找哈希表，看是否有内容完全相同的已有 block
        4. 如果命中（cache hit），直接复用，跳过该 block 的计算
        5. 如果未命中（cache miss），分配新的空闲 block

        一旦某个 block 未命中，后续所有 block 都不可能命中（因为哈希链断了）。

        Args:
            seq: 需要分配 block 的新序列
        """
        assert not seq.block_table    # 确保序列还没有分配过 block

        h = -1                # 上一个 block 的哈希值（链式哈希的前缀）
        cache_miss = False    # 一旦出现 miss，后续全部 miss

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)   # 获取第 i 个 block 的 token 内容

            # 只有完整的 block（token 数 == block_size）才计算哈希
            # 最后一个 block 可能不满，不参与 Prefix Cache
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1

            # 在哈希表中查找是否有匹配的 block
            block_id = self.hash_to_block_id.get(h, -1)

            # 即使哈希匹配，也要验证 token 内容是否完全相同（防止哈希冲突）
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True    # 标记为 miss，后续不再尝试匹配

            if cache_miss:
                # Cache Miss：分配一个新的空闲 block
                block_id = self.free_block_ids[0]   # 取空闲列表头部的 block
                block = self._allocate_block(block_id)
            else:
                # Cache Hit：复用已有的 block
                seq.num_cached_tokens += self.block_size   # 记录命中的 token 数
                if block_id in self.used_block_ids:
                    # block 正在被其他序列使用，增加引用计数
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # block 在空闲列表中（但内容仍有效），重新分配
                    block = self._allocate_block(block_id)

            # 如果是完整 block（哈希有效），更新 block 的哈希和内容，注册到查找表
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            # 将 block ID 追加到序列的 block 映射表
            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        """
        释放一个序列占用的所有 block（序列完成或被抢占时调用）。

        逆序释放是为了让最早分配的 block 最后被放回空闲列表，
        这样 Prefix Cache 的前缀 block 可以在空闲列表中停留更久，
        增加被后续请求复用的机会。

        Args:
            seq: 要释放 block 的序列
        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1          # 引用计数 -1
            if block.ref_count == 0:
                self._deallocate_block(block_id)   # 引用为 0 时回收
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """
        判断 decode 阶段是否能为序列追加新的 KV 数据。

        decode 每步生成一个新 token，需要将其 KV 写入 Cache。
        只有当新 token 跨越 block 边界时（即开始一个新 block），才需要分配新 block。
        判断条件：len(seq) % block_size == 1 表示新 token 是一个新 block 的第一个 token。

        Args:
            seq: 当前序列
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """
        在 decode 阶段为序列处理 block 追加逻辑。

        三种情况：
        1. 新 token 是新 block 的第一个（len % block_size == 1）：分配新 block
        2. 新 token 刚好填满一个 block（len % block_size == 0）：计算哈希并注册
        3. 其他情况：不需要操作（当前 block 还有空间）

        Args:
            seq: 当前序列
        """
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]

        if len(seq) % self.block_size == 1:
            # 情况 1：新 token 开启了一个新 block
            assert last_block.hash != -1        # 上一个 block 应该已经填满并计算了哈希
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)      # 分配新 block
            block_table.append(block_id)        # 添加到 block 映射表

        elif len(seq) % self.block_size == 0:
            # 情况 2：最后一个 block 刚好被填满
            assert last_block.hash == -1        # 该 block 之前没有计算过哈希
            token_ids = seq.block(seq.num_blocks-1)
            # 计算链式哈希：前缀是倒数第二个 block 的哈希
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id   # 注册到查找表

        else:
            # 情况 3：当前 block 还有空间，不需要操作
            assert last_block.hash == -1
