"""
LLMEngine —— 推理引擎的核心，协调调度器和模型执行器完成整个推理流程。

LLMEngine 是整个 nano-vllm 的"大脑"，它的主要职责是：
1. 初始化所有组件：ModelRunner（模型执行器）、Scheduler（调度器）、Tokenizer（分词器）
2. 支持张量并行（Tensor Parallelism）：用多进程管理多块 GPU
3. 提供 generate() 方法：接收用户输入，执行推理循环，返回生成结果
4. 实现 step() 方法：单步推理循环（调度 → 模型前向 → 后处理）

== 推理循环 ==

generate() 内部的核心循环：
    while 还有未完成的序列:
        step()  → 调度一批序列 → 模型前向计算 → 后处理（追加 token、判断结束）

每次 step() 要么是一次 prefill（处理新 prompt），要么是一次 decode（生成一个 token）。
"""

import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    """
    LLM 推理引擎，管理从请求到输出的整个推理流程。

    在张量并行（TP > 1）模式下，会启动多个子进程，每个进程持有一块 GPU：
    - Rank 0（主进程）：负责调度、采样、结果收集
    - Rank 1~N-1（子进程）：只负责模型前向计算，通过共享内存接收指令
    """

    def __init__(self, model, **kwargs):
        """
        初始化推理引擎。

        Args:
            model: 模型路径（本地 HuggingFace 格式目录）
            **kwargs: 可选参数，会传递给 Config（如 enforce_eager, tensor_parallel_size 等）

        初始化流程：
        1. 创建 Config（解析参数 + 加载模型配置）
        2. 启动 TP 子进程（如果 tensor_parallel_size > 1）
        3. 创建 rank 0 的 ModelRunner（加载模型、分配 KV Cache、捕获 CUDA Graph）
        4. 加载 Tokenizer（用于文本←→token ID 的转换）
        5. 创建 Scheduler（调度器）
        """
        # 从 kwargs 中提取 Config 支持的参数（忽略不认识的参数）
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # ========== 张量并行：启动子进程 ==========
        self.ps = []        # 子进程列表
        self.events = []    # 用于通知子进程的 Event 列表

        # 使用 "spawn" 方式创建子进程（每个子进程有独立的 Python 解释器和 CUDA 上下文）
        ctx = mp.get_context("spawn")

        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()    # 创建进程间同步事件（用于唤醒子进程）
            # 启动子进程：每个子进程会创建自己的 ModelRunner 并进入 loop() 等待指令
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # ========== 创建主进程的 ModelRunner ==========
        # rank=0 的 ModelRunner 在主进程中运行
        # 注意：对于 rank 0，event 参数是一个列表（用于通知所有子进程）
        self.model_runner = ModelRunner(config, 0, self.events)

        # ========== 加载分词器 ==========
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id    # 设置 EOS token ID

        # ========== 创建调度器 ==========
        self.scheduler = Scheduler(config)

        # 注册退出钩子：程序结束时自动清理资源
        atexit.register(self.exit)

    def exit(self):
        """清理资源：通知子进程退出，销毁 ModelRunner。"""
        self.model_runner.call("exit")    # 通知所有 GPU 执行退出操作
        del self.model_runner
        for p in self.ps:
            p.join()    # 等待所有子进程结束

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加一个推理请求。

        Args:
            prompt: 用户输入，可以是字符串或已编码的 token ID 列表
            sampling_params: 采样参数
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)    # 文本 → token IDs
        seq = Sequence(prompt, sampling_params)       # 创建序列对象
        self.scheduler.add(seq)                       # 交给调度器管理

    def step(self):
        """
        执行单步推理 —— 这是推理引擎的核心方法。

        流程：
        1. 调度（schedule）：从调度器获取本步要执行的序列和阶段类型
        2. 模型前向（run）：ModelRunner 执行模型计算，得到每个序列的下一个 token
        3. 后处理（postprocess）：追加 token，检查终止条件
        4. 收集已完成的序列

        Returns:
            (outputs, num_tokens)
            - outputs: 已完成序列的 (seq_id, completion_token_ids) 列表
            - num_tokens: 用于计算吞吐量的 token 数
              - 正数 = prefill 阶段处理的 token 数
              - 负数 = decode 阶段的序列数（取负以区分两种阶段）
        """
        # 1. 调度器决定本步执行哪些序列
        seqs, is_prefill = self.scheduler.schedule()

        # 2. 调用 ModelRunner 执行模型前向计算
        #    call("run", ...) 会同时通知其他 TP rank 执行相同的操作
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 3. 后处理：追加 token，检查是否完成
        self.scheduler.postprocess(seqs, token_ids)

        # 4. 收集已完成序列的结果
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]

        # 计算 token 数（用于显示吞吐量）：
        # prefill 阶段：总处理 token 数（正数）
        # decode 阶段：-序列数（负数），因为每个序列只生成 1 个 token
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def is_finished(self):
        """判断是否所有请求都已完成生成。"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        批量推理的主入口 —— 用户调用的核心方法。

        Args:
            prompts: 输入列表，每个元素可以是字符串或 token ID 列表
            sampling_params: 采样参数，可以是单个（所有 prompt 共享）或列表（每个 prompt 各自的）
            use_tqdm: 是否显示进度条

        Returns:
            按输入顺序排列的结果列表，每个元素是 {"text": "...", "token_ids": [...]}

        推理流程：
        1. 将所有 prompt 加入调度队列
        2. 反复执行 step() 直到所有序列完成
        3. 按 seq_id 排序，确保输出顺序与输入一致
        4. 用 tokenizer 将 token_ids 解码为文本
        """
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)

        # 如果 sampling_params 是单个，复制为列表
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        # 1. 将所有请求加入调度队列
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # 2. 推理循环
        outputs = {}    # {seq_id: completion_token_ids}
        prefill_throughput = decode_throughput = 0.

        while not self.is_finished():
            t = perf_counter()    # 记录开始时间
            output, num_tokens = self.step()

            # 计算并显示吞吐量
            if use_tqdm:
                if num_tokens > 0:
                    # prefill 阶段的吞吐量（tokens/秒）
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    # decode 阶段的吞吐量（tokens/秒）
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })

            # 收集已完成序列的结果
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)

        # 3. 按 seq_id 排序（确保与输入顺序一致）
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]

        # 4. 将 token_ids 解码为文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]

        if use_tqdm:
            pbar.close()
        return outputs
