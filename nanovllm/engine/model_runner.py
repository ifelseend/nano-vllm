"""
ModelRunner —— 模型执行器，负责模型的加载、推理、CUDA Graph 捕获和多 GPU 协调。

这是整个引擎中最复杂的模块，包含以下核心功能：

1. **模型加载与初始化**：
   - 使用 NCCL 初始化多 GPU 进程组
   - 加载 Qwen3 模型权重
   - 预热模型（warmup）以触发 torch.compile 编译

2. **KV Cache 分配**：
   - 根据 GPU 可用显存计算最大 block 数
   - 分配统一的 KV Cache 张量并绑定到每层 Attention

3. **输入准备**：
   - prepare_prefill()：构建变长 prefill 输入（使用 cu_seqlens 格式）
   - prepare_decode()：构建 decode 输入（每个序列只有 1 个 token）

4. **CUDA Graph 捕获**：
   - 为不同 batch size 预录 CUDA Graph，加速 decode 阶段

5. **多 GPU 通信**：
   - Rank 0 通过共享内存（SharedMemory）向其他 rank 广播指令
   - 使用 multiprocessing.Event 进行进程间同步

== 关键概念：CUDA Graph ==

CUDA Graph 是 NVIDIA 提供的优化技术：
- 正常执行时，每个 CUDA kernel 都需要 CPU 逐个 launch，有很高的 CPU 开销
- CUDA Graph 将一系列 kernel 调用"录制"成一张图，之后整张图一次性提交给 GPU
- 特别适合 decode 阶段：每步的计算模式相同（只有输入数据不同），
  但 launch 大量小 kernel 的 CPU 开销占了推理延迟的很大比例

== 关键概念：cu_seqlens（cumulative sequence lengths）==

Flash Attention 使用 "packed" 格式处理变长输入：
- 将多个序列的 token 拼接成一个长序列
- 用 cu_seqlens 数组记录每个序列的起止位置
- 例如有 3 个序列长度分别为 [4, 7, 3]：
  cu_seqlens = [0, 4, 11, 14]
  表示第 1 个序列占位置 0~3，第 2 个占 4~10，第 3 个占 11~13
"""

import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    """
    模型执行器：管理模型的加载、推理执行和多 GPU 协调。
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        """
        初始化模型执行器。

        Args:
            config: 全局配置
            rank: 当前 GPU 的编号（0 = 主 GPU）
            event: 进程间同步事件
                - rank 0: event 是一个列表，用于通知所有子进程
                - rank > 0: event 是单个 Event，用于接收主进程通知
        """
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size   # GPU 总数
        self.rank = rank                                # 当前 GPU 编号
        self.event = event

        # ========== 1. 初始化分布式进程组 ==========
        # NCCL 是 NVIDIA 的 GPU 集合通信库，用于多 GPU 之间的数据传输
        # "tcp://localhost:2333" 是 rank 之间的通信地址
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)    # 每个 rank 绑定对应的 GPU

        # ========== 2. 创建并加载模型 ==========
        # 临时设置默认 dtype 和 device，使模型参数直接在 GPU 上以正确的精度创建
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)    # 如 bfloat16
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)          # 创建模型结构
        load_model(self.model, config.model)               # 加载预训练权重
        self.sampler = Sampler()                           # 创建采样器

        # ========== 3. 预热模型（Warmup）==========
        # 目的：(1) 触发 torch.compile 编译 (2) 测量显存峰值
        self.warmup_model()

        # ========== 4. 分配 KV Cache ==========
        # 根据剩余显存计算最大 block 数并分配
        self.allocate_kv_cache()

        # ========== 5. 捕获 CUDA Graph（如果启用）==========
        if not self.enforce_eager:
            self.capture_cudagraph()

        # 恢复默认 dtype 和 device
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # ========== 6. 多 GPU 通信设置 ==========
        if self.world_size > 1:
            if rank == 0:
                # 主进程创建共享内存（1MB），用于向子进程传递指令
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()    # 等待所有 rank 就绪
            else:
                dist.barrier()    # 等待主进程创建好共享内存
                self.shm = SharedMemory(name="nanovllm")    # 连接共享内存
                self.loop()       # 子进程进入事件循环，等待主进程指令

    def exit(self):
        """
        清理资源，销毁进程组。
        所有 rank 都需要调用此方法。
        """
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()              # 等待所有 rank 都关闭共享内存
            if self.rank == 0:
                self.shm.unlink()       # 主进程负责删除共享内存
        if not self.enforce_eager:
            del self.graphs, self.graph_pool    # 释放 CUDA Graph
        torch.cuda.synchronize()
        dist.destroy_process_group()    # 销毁 NCCL 进程组

    def loop(self):
        """
        子进程（rank > 0）的事件循环。

        持续等待主进程通过共享内存发送指令，执行对应操作。
        收到 "exit" 指令时退出循环。
        """
        while True:
            method_name, args = self.read_shm()    # 阻塞等待指令
            self.call(method_name, *args)           # 执行指令
            if method_name == "exit":
                break

    def read_shm(self):
        """
        从共享内存读取指令（子进程调用）。

        共享内存格式：
        - 前 4 字节：数据长度（小端序 int32）
        - 后续 N 字节：pickle 序列化的 [method_name, arg1, arg2, ...]

        阻塞等待主进程通过 Event 发出信号后才读取。
        """
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()     # 阻塞，直到主进程 set() 该 event
        n = int.from_bytes(self.shm.buf[0:4], "little")           # 读取数据长度
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])    # 反序列化指令
        self.event.clear()    # 清除 event（为下一次等待做准备）
        return method_name, args

    def write_shm(self, method_name, *args):
        """
        将指令写入共享内存并通知所有子进程（主进程调用）。

        Args:
            method_name: 要调用的方法名（如 "run" 或 "exit"）
            *args: 方法参数
        """
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])    # 序列化指令
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")    # 写入数据长度
        self.shm.buf[4:n+4] = data                      # 写入数据内容
        for event in self.event:
            event.set()    # 唤醒所有子进程

    def call(self, method_name, *args):
        """
        统一的方法调用入口：主进程会先广播指令给子进程，然后执行本地方法。

        Args:
            method_name: 方法名
            *args: 方法参数

        Returns:
            方法的返回值（只有 rank 0 关心返回值）
        """
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)    # 广播给所有子进程
        method = getattr(self, method_name, None)
        return method(*args)                      # 执行本地方法

    def warmup_model(self):
        """
        模型预热（Warmup）。

        目的：
        1. 触发 torch.compile 的 JIT 编译（首次运行会编译计算图）
        2. 测量显存峰值（用于计算 KV Cache 可用空间）

        使用最大可能的输入尺寸进行一次前向传播，确保所有代码路径都被编译。
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        max_num_batched_tokens = self.config.max_num_batched_tokens
        max_model_len = self.config.max_model_len
        # 计算最大 batch：在不超过 max_num_batched_tokens 的前提下，最多放多少个最长序列
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        # 创建虚拟输入进行前向传播
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)    # 执行一次 prefill
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        """
        根据 GPU 剩余显存分配 KV Cache。

        计算公式：
            可用显存 = GPU 总显存 × gpu_memory_utilization - 已用显存 - 显存峰值 + 当前占用
            num_blocks = 可用显存 / 单个 block 的字节数

        单个 block 的字节数 = 2（K + V）× num_layers × block_size × num_kv_heads × head_dim × dtype_size

        KV Cache 张量形状：[2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        - 2 = K 和 V 各一份
        - 所有层的 KV Cache 存储在同一个大张量中，通过切片绑定到各层
        """
        config = self.config
        hf_config = config.hf_config

        # 查询 GPU 显存信息
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]       # 分配的峰值显存
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"] # 当前分配的显存

        # 计算每个 KV head 的维度信息（考虑张量并行切分）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)

        # 计算单个 block 占用的字节数
        # 2: K 和 V 各一份
        # num_hidden_layers: Transformer 层数
        # block_size: 每个 block 的 token 数
        # num_kv_heads × head_dim: 每个 token 的 KV 向量大小
        # torch_dtype.itemsize: 数据类型的字节数（如 bf16 = 2 bytes）
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize

        # 计算可分配的 block 数
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 分配 KV Cache 大张量
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)

        # 将每层 Attention 模块的 k_cache 和 v_cache 绑定到大张量的对应切片
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]    # K cache: [num_blocks, block_size, heads, dim]
                module.v_cache = self.kv_cache[1, layer_id]    # V cache: 同上
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        """
        将每个序列的 block_table 对齐并转为 CUDA 张量。

        不同序列的 block_table 长度不同（因为序列长度不同），
        需要 pad 到相同长度后才能组成批次张量。

        Args:
            seqs: 序列列表

        Returns:
            block_tables: [batch_size, max_num_blocks] 的 int32 张量
        """
        max_len = max(len(seq.block_table) for seq in seqs)
        # 用 -1 填充较短的 block_table
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """
        准备 Prefill 阶段的模型输入。

        Prefill 处理变长输入，使用 Flash Attention 的 "packed" 格式：
        - 所有序列的 token 拼接成一个长序列
        - 用 cu_seqlens_q 和 cu_seqlens_k 记录每个序列的边界

        对于 Prefix Cache 命中的 token，input_ids 中不包含它们（因为不需要重新计算 Q），
        但 cu_seqlens_k 仍然包含它们（因为 KV Cache 中已有缓存的 K/V）。
        所以可能出现 cu_seqlens_q < cu_seqlens_k 的情况。

        slot_mapping：每个输入 token 要写入 KV Cache 的物理位置。
        通过 block_table 和 block_size 计算得出。

        Args:
            seqs: 需要 prefill 的序列列表

        Returns:
            (input_ids, positions) 两个 CUDA 张量
        """
        input_ids = []        # 输入 token ID 列表（跳过已缓存的 token）
        positions = []        # 每个 token 的位置编码索引
        cu_seqlens_q = [0]    # Q 的累积序列长度（不含缓存 token）
        cu_seqlens_k = [0]    # K 的累积序列长度（含缓存 token）
        max_seqlen_q = 0      # 批次中最长的 Q 长度
        max_seqlen_k = 0      # 批次中最长的 K 长度
        slot_mapping = []     # 每个 token 在 KV Cache 中的写入位置
        block_tables = None   # block 映射表（仅 prefix cache 时使用）

        for seq in seqs:
            seqlen = len(seq)

            # 跳过已缓存的 token（prefix cache 命中的部分不需要重新计算）
            input_ids.extend(seq[seq.num_cached_tokens:])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))

            # Q 的长度 = 总长度 - 缓存长度（只需要计算未缓存的部分）
            seqlen_q = seqlen - seq.num_cached_tokens
            # K 的长度 = 总长度（注意力需要访问所有 token 的 KV，包括缓存的）
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if not seq.block_table:    # warmup 阶段没有 block_table
                continue

            # 计算 slot_mapping：每个未缓存 token 要写入 KV Cache 的物理位置
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size    # block 的起始 slot
                if i != seq.num_blocks - 1:
                    end = start + self.block_size               # 完整 block
                else:
                    end = start + seq.last_block_num_tokens     # 最后一个 block 可能不满
                slot_mapping.extend(list(range(start, end)))

        # 如果存在 prefix cache（K 的总长度 > Q 的总长度），需要 block_tables
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)

        # 转为 CUDA 张量（pin_memory + non_blocking 实现 CPU→GPU 异步传输）
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 设置全局上下文，供 Attention 层读取
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """
        准备 Decode 阶段的模型输入。

        Decode 阶段的特点：
        - 每个序列只输入 1 个 token（上一步生成的 last_token）
        - 但注意力需要访问所有之前的 KV Cache（通过 block_table 索引）
        - context_lens 记录每个序列的总长度（决定注意力的范围）

        Args:
            seqs: 需要 decode 的序列列表

        Returns:
            (input_ids, positions) 两个 CUDA 张量
        """
        input_ids = []        # 每个序列的最后一个 token
        positions = []        # 每个 token 的位置（= 序列长度 - 1）
        slot_mapping = []     # 新 token 在 KV Cache 中的写入位置
        context_lens = []     # 每个序列的总长度（用于注意力计算范围）

        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            # 新 token 的 slot = 最后一个 block 的起始位置 + block 内的偏移
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)

        # 转为 CUDA 张量
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)

        # 设置全局上下文
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """
        准备采样阶段的参数（收集每个序列的 temperature）。

        只有 rank 0 需要执行采样（其他 rank 不需要 logits）。

        Returns:
            temperatures: [batch_size] 的 float32 张量
        """
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """
        执行模型前向推理。

        三种执行路径：
        1. Prefill：直接执行模型（prefill 的输入形状变化大，不适合 CUDA Graph）
        2. Decode + enforce_eager：直接执行模型（用于调试）
        3. Decode + CUDA Graph：使用预录的 graph.replay()（最快）

        对于 CUDA Graph 路径：
        - 找到大于等于当前 batch size 的最小的预录 graph
        - 将输入数据拷贝到 graph 录制时使用的缓冲区
        - 调用 graph.replay() 执行
        - 从输出缓冲区取出结果

        Args:
            input_ids: token ID 张量
            positions: 位置编码索引张量
            is_prefill: 是否是 prefill 阶段

        Returns:
            logits: 词表大小的 logits 张量
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # 直接执行模型前向
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # ========== CUDA Graph 路径 ==========
            bs = input_ids.size(0)    # 当前 batch size
            context = get_context()

            # 找到大于等于 bs 的最小的预录 batch size
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars

            # 将实际输入拷贝到 graph 的缓冲区
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions

            # slot_mapping 先填 -1（padding），再拷贝实际值
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping

            # context_lens 先清零，再拷贝实际值
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens

            # block_tables 拷贝（只拷贝有效部分）
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            # 重放 CUDA Graph（一次性执行所有录制的 kernel）
            graph.replay()

            # 从输出缓冲区取出结果，计算 logits
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """
        完整的单步推理流程。

        Args:
            seqs: 本步要执行的序列列表
            is_prefill: 是否是 prefill 阶段

        Returns:
            token_ids: 每个序列生成的 token ID 列表（仅 rank 0 返回，其他返回 None）
        """
        # 1. 准备输入：根据是 prefill 还是 decode 走不同的逻辑
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)

        # 2. 准备采样参数（只有 rank 0 需要）
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None

        # 3. 模型前向推理
        logits = self.run_model(input_ids, positions, is_prefill)

        # 4. 采样下一个 token（只有 rank 0 执行，其他 rank 不需要 logits）
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None

        # 5. 重置全局上下文
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        """
        捕获 CUDA Graph —— 为不同 batch size 预录计算图。

        录制过程：
        1. 预分配所有输入/输出缓冲区（使用最大 batch size）
        2. 对每个 batch size（从大到小）：
           a. 先执行一次 warmup（确保内部状态就绪）
           b. 在 torch.cuda.graph() 上下文中执行一次前向（录制 kernel 调用序列）
           c. 保存录制的 graph

        预录的 batch sizes: 1, 2, 4, 8, 16, 32, ..., max_bs
        从大到小录制是为了共享 graph_pool（内存池），减少显存占用。

        运行时：对于实际的 batch size，选择最小的大于等于它的预录 graph，
        将输入拷贝到缓冲区，replay() 执行，从输出缓冲区取结果。
        """
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)    # 最大 batch size（上限 512）
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 预分配输入/输出缓冲区（使用最大 batch size）
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        # 要录制的 batch sizes: 1, 2, 4, 8, 16, 32, 48, 64, ..., max_bs
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None    # CUDA Graph 内存池（所有 graph 共享）

        for bs in reversed(self.graph_bs):    # 从大到小录制
            graph = torch.cuda.CUDAGraph()

            # 设置上下文
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])

            # Warmup：先执行一次，确保内部状态就绪
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

            # 录制 CUDA Graph
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

            # 第一个 graph 创建内存池，后续 graph 复用
            if self.graph_pool is None:
                self.graph_pool = graph.pool()

            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # 保存缓冲区引用（运行时需要向这些缓冲区写入实际数据）
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
