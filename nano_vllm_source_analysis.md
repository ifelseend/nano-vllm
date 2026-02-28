# Nano-vLLM 源码深度解读

> **面向初学者的 LLM 推理引擎源码分析报告**
> 项目地址：[GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)

---

## 一、项目概述

Nano-vLLM 是一个 **从零实现的轻量级 vLLM**，仅用约 **1200 行 Python 代码** 就实现了一套完整的 LLM 推理引擎，包含以下核心特性：

| 特性 | 说明 |
|------|------|
| **PagedAttention** | 基于分块的 KV Cache 内存管理，避免显存浪费 |
| **Continuous Batching** | 动态调度 prefill/decode 请求，提高 GPU 利用率 |
| **Prefix Caching** | 对相同前缀的 prompt 复用已计算的 KV Cache |
| **Tensor Parallelism** | 多 GPU 张量并行，通过 NCCL + 共享内存协调 |
| **CUDA Graph** | 捕获 decode 计算图，减少 kernel launch 开销 |
| **Triton Kernel** | 使用 Triton 编写高效的 KV Cache 写入内核 |

---

## 二、整体架构

```mermaid
graph TD
    User["用户代码"] --> LLM["LLM (llm.py)"]
    LLM --> Engine["LLMEngine (llm_engine.py)"]
    Engine --> Scheduler["Scheduler (scheduler.py)"]
    Engine --> Runner["ModelRunner (model_runner.py)"]
    Scheduler --> BlockMgr["BlockManager (block_manager.py)"]
    Scheduler --> Seq["Sequence (sequence.py)"]
    Runner --> Model["Qwen3ForCausalLM (qwen3.py)"]
    Runner --> Sampler["Sampler (sampler.py)"]
    Model --> Layers["Layers 层"]
    Layers --> Attn["Attention + Triton Kernel"]
    Layers --> Linear["TP Linear Layers"]
    Layers --> RoPE["RotaryEmbedding"]
    Layers --> Norm["RMSNorm"]
    Layers --> Act["SiluAndMul"]
    Layers --> Embed["VocabParallelEmbedding"]
```

项目分为 **四大模块**：

| 模块 | 文件 | 职责 |
|------|------|------|
| **入口** | `llm.py`, `__init__.py` | 暴露用户 API |
| **引擎层** | `engine/` 下 5 个文件 | 请求调度、内存管理、模型执行 |
| **算子层** | `layers/` 下 7 个文件 | Attention、Linear、RoPE 等基础算子 |
| **模型层** | `models/qwen3.py` | Qwen3 模型定义 |
| **工具** | `utils/context.py`, `utils/loader.py` | 全局上下文、权重加载 |

---

## 三、用户入口与配置

### 3.1 使用方式 ([example.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/example.py))

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(["Hello, Nano-vLLM."], sampling_params)
```

API 与 vLLM 高度一致：创建 `LLM` 实例 → 配置采样参数 → 调用 `generate`。

### 3.2 Config ([config.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/config.py))

```python
@dataclass
class Config:
    model: str                          # 模型路径
    max_num_batched_tokens: int = 16384 # 一次 prefill 最大 token 数
    max_num_seqs: int = 512             # 最大并发序列数
    max_model_len: int = 4096           # 单序列最大长度
    gpu_memory_utilization: float = 0.9 # GPU 显存利用率上限
    tensor_parallel_size: int = 1       # 张量并行度（GPU 数）
    enforce_eager: bool = False         # True=禁用 CUDA Graph
    kvcache_block_size: int = 256       # KV Cache 分块大小
```

> [!NOTE]
> `__post_init__` 会自动读取 HuggingFace 模型配置，并将 `max_model_len` 限制在模型支持的 `max_position_embeddings` 以内。

### 3.3 SamplingParams ([sampling_params.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/sampling_params.py))

仅支持三个参数：`temperature`（温度采样）、`max_tokens`（最大生成长度）、`ignore_eos`（是否忽略结束符）。注意 **不支持贪心采样**（temperature 不能为 0）。

---

## 四、引擎层详解

### 4.1 LLMEngine — 推理引擎主循环

文件：[llm_engine.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/llm_engine.py)

#### 初始化流程

```mermaid
sequenceDiagram
    participant User
    participant LLMEngine
    participant ModelRunner
    participant Scheduler

    User->>LLMEngine: __init__(model, **kwargs)
    LLMEngine->>LLMEngine: 创建 Config
    loop 对于 rank 1..N-1 (TP > 1)
        LLMEngine->>ModelRunner: 启动子进程（spawn）
    end
    LLMEngine->>ModelRunner: 创建 rank=0 的 ModelRunner
    LLMEngine->>Scheduler: 创建 Scheduler
```

**关键逻辑**：当 `tensor_parallel_size > 1` 时，rank 1~N-1 的 `ModelRunner` 以**子进程**方式启动，通过 `multiprocessing.Event` 和共享内存通信。rank 0 在主进程中运行。

#### generate 方法 — 核心推理循环

```python
def generate(self, prompts, sampling_params, use_tqdm=True):
    # 1. 将所有 prompt 加入调度队列
    for prompt, sp in zip(prompts, sampling_params):
        self.add_request(prompt, sp)

    # 2. 循环调度直到所有序列完成
    while not self.is_finished():
        output, num_tokens = self.step()   # ← 核心：一步推理
        for seq_id, token_ids in output:
            outputs[seq_id] = token_ids

    # 3. 解码输出
    return [{"text": tokenizer.decode(ids), "token_ids": ids} for ids in outputs]
```

#### step 方法 — 单步推理

```python
def step(self):
    seqs, is_prefill = self.scheduler.schedule()       # 1. 调度器选出本轮序列
    token_ids = self.model_runner.call("run", seqs, is_prefill)  # 2. 模型前向
    self.scheduler.postprocess(seqs, token_ids)        # 3. 后处理（追加token、判断结束）
    outputs = [(seq.seq_id, seq.completion_token_ids)
               for seq in seqs if seq.is_finished]     # 4. 收集已完成序列
    return outputs, num_tokens
```

> [!IMPORTANT]
> `step` 是整个引擎的心脏：**调度 → 执行 → 后处理** 的循环。每一步要么是 prefill（处理新 prompt），要么是 decode（逐 token 生成）。

---

### 4.2 Sequence — 序列状态管理

文件：[sequence.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/sequence.py)

一个 `Sequence` 代表一条用户请求，贯穿其整个生命周期：

```
WAITING → RUNNING → FINISHED
              ↑         ↓
              └─ (被抢占) ←┘
```

**核心属性**：

| 属性 | 含义 |
|------|------|
| `token_ids` | 完整 token 序列（prompt + 已生成） |
| `num_prompt_tokens` | prompt 长度，用于分隔 prompt/completion |
| `num_cached_tokens` | Prefix Cache 命中的 token 数 |
| `block_table` | 该序列在 KV Cache 中占用的物理 block ID 列表 |
| `last_token` | 最后一个 token（decode 阶段的输入） |

**序列化优化**：`__getstate__` / `__setstate__` 用于跨进程传输时减小数据量——decode 阶段只传输 `last_token` 而非整个 `token_ids`。

---

### 4.3 Scheduler — 调度器

文件：[scheduler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/scheduler.py)

调度器维护两个队列：

```
waiting 队列（新请求）──→ running 队列（正在生成）──→ 完成/抢占
```

#### 调度策略（`schedule` 方法）

```mermaid
flowchart TD
    A["schedule()"] --> B{"waiting 队列有序列？"}
    B -->|是| C["尝试 Prefill 调度"]
    C --> D{"token数 ≤ max_batched_tokens？\n且能分配 block？"}
    D -->|是| E["分配 KV Cache block\n加入 running 队列"]
    D -->|否| F{"已调度到序列？"}
    F -->|是| G["返回 prefill 批次"]
    F -->|否| H["进入 Decode 调度"]
    B -->|否| H
    H --> I["从 running 队列取序列"]
    I --> J{"能追加 block？"}
    J -->|是| K["加入 decode 批次"]
    J -->|否| L["抢占最后加入的序列"]
```

**核心原则**：
1. **Prefill 优先**：`waiting` 非空时优先做 prefill
2. **受限于资源**：受 `max_num_seqs`、`max_num_batched_tokens`、可用 block 数约束
3. **抢占机制**：decode 时如果 KV Cache 不够，会**抢占**（preempt）最后加入的序列，将其退回 `waiting` 并释放 block

#### 后处理（`postprocess` 方法）

```python
def postprocess(self, seqs, token_ids):
    for seq, token_id in zip(seqs, token_ids):
        seq.append_token(token_id)
        if token_id == self.eos or seq.num_completion_tokens == seq.max_tokens:
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
```

每生成一个 token，检查是否遇到 EOS 或达到最大长度，若是则标记完成并释放资源。

---

### 4.4 BlockManager — PagedAttention 内存管理

文件：[block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py)

> [!TIP]
> **PagedAttention 核心思想**：将 KV Cache 从"每序列连续分配"改为"分块管理"（类似操作系统虚拟内存的分页机制），大幅减少显存碎片。

#### Block 数据结构

```python
class Block:
    block_id: int        # 物理 block 编号
    ref_count: int       # 引用计数（支持 prefix cache 共享）
    hash: int            # 内容哈希（用于 prefix cache 匹配）
    token_ids: list[int] # 该 block 存储的 token 内容
```

#### Prefix Caching 原理

分配 block 时通过 **xxhash 哈希链** 检测是否命中已有缓存：

```python
def allocate(self, seq):
    h = -1
    cache_miss = False
    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        # 只有完整 block 才计算哈希（链式：当前 block 内容 + 前一个 block 哈希）
        h = compute_hash(token_ids, h) if len(token_ids) == block_size else -1
        block_id = self.hash_to_block_id.get(h, -1)

        if block_id == -1 or blocks[block_id].token_ids != token_ids:
            cache_miss = True   # 一旦 miss，后续全部 miss

        if cache_miss:
            block_id = self.free_block_ids[0]    # 分配新 block
            self._allocate_block(block_id)
        else:
            seq.num_cached_tokens += block_size  # 命中！跳过计算
```

**哈希链**保证：只有当所有前缀 block 都相同时才认为缓存命中，避免冲突。

#### Decode 阶段的 block 追加（`may_append`）

当序列生成新 token 导致跨越 block 边界时，需要分配新的物理 block；当一个 block 被填满时，计算其哈希并注册到缓存表。

---

### 4.5 ModelRunner — 模型执行器

文件：[model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py)

这是最复杂的模块，负责：模型加载、KV Cache 分配、输入准备、前向推理、CUDA Graph 捕获、多 GPU 协调。

#### 初始化流程

```python
def __init__(self, config, rank, event):
    dist.init_process_group("nccl", ...)   # 1. 初始化 NCCL
    self.model = Qwen3ForCausalLM(config)  # 2. 创建模型
    load_model(self.model, config.model)   # 3. 加载权重
    self.warmup_model()                    # 4. 预热（触发编译 + 测内存峰值）
    self.allocate_kv_cache()               # 5. 分配 KV Cache
    if not enforce_eager:
        self.capture_cudagraph()           # 6. 捕获 CUDA Graph
```

#### KV Cache 分配（`allocate_kv_cache`）

```python
def allocate_kv_cache(self):
    # 根据 GPU 剩余显存计算可分配的 block 数
    free, total = torch.cuda.mem_get_info()
    block_bytes = 2 * num_layers * block_size * num_kv_heads * head_dim * dtype_size
    num_blocks = (total * 0.9 - used - peak + current) // block_bytes

    # 分配统一 KV Cache 张量: [2, layers, blocks, block_size, heads, dim]
    self.kv_cache = torch.empty(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)

    # 将每层 Attention 的 k_cache/v_cache 指向对应切片
    for module in self.model.modules():
        if hasattr(module, "k_cache"):
            module.k_cache = self.kv_cache[0, layer_id]
            module.v_cache = self.kv_cache[1, layer_id]
```

> [!NOTE]
> KV Cache 以 `[num_blocks, block_size, num_kv_heads, head_dim]` 布局存储，每个 block 容纳 `block_size`（默认 256）个 token 的 K/V 向量。

#### Prefill 输入准备（`prepare_prefill`）

Prefill 处理**变长**输入，使用 `cu_seqlens`（cumulative sequence lengths）描述批次中每个序列的边界：

```python
def prepare_prefill(self, seqs):
    for seq in seqs:
        input_ids.extend(seq[seq.num_cached_tokens:])   # 跳过已缓存 token
        positions.extend(range(seq.num_cached_tokens, len(seq)))
        cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
        cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
        # 计算每个 token 应写入 KV Cache 的位置 (slot_mapping)
        for i in range(num_cached_blocks, num_blocks):
            start = block_table[i] * block_size
            slot_mapping.extend(range(start, end))
```

#### Decode 输入准备（`prepare_decode`）

Decode 阶段每个序列只输入**一个 token**（上一步生成的）：

```python
def prepare_decode(self, seqs):
    for seq in seqs:
        input_ids.append(seq.last_token)           # 只要最后一个 token
        positions.append(len(seq) - 1)
        slot_mapping.append(block * block_size + offset)  # 新 token 的写入位置
        context_lens.append(len(seq))              # 当前总长度
```

#### CUDA Graph 捕获（`capture_cudagraph`）

```python
def capture_cudagraph(self):
    # 为不同 batch size 各捕获一张 CUDA Graph: 1,2,4,8,16,32,...,512
    for bs in reversed(self.graph_bs):
        graph = torch.cuda.CUDAGraph()
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
        with torch.cuda.graph(graph, self.graph_pool):
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
        self.graphs[bs] = graph
```

> [!IMPORTANT]
> CUDA Graph 将整个 decode 的 kernel 调用链"录制"下来，后续只需 `graph.replay()` 即可执行，极大减少 CPU→GPU 的 launch 开销。仅用于 decode（batch size ≤ 512），prefill 因形状变化大而不适用。

#### 多 GPU 通信

Rank 0 通过 **共享内存**（SharedMemory）向其他 rank 广播方法名和参数：

```python
def write_shm(self, method_name, *args):
    data = pickle.dumps([method_name, *args])
    self.shm.buf[0:4] = len(data).to_bytes(4, "little")
    self.shm.buf[4:n+4] = data
    for event in self.event:
        event.set()   # 唤醒子进程
```

子进程在 `loop()` 中等待 Event 被 set，读取共享内存中的指令并执行。

---

## 五、算子层（Layers）详解

### 5.1 Attention — 注意力计算 + KV Cache

文件：[attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py)

#### Triton KV Cache 写入内核

```python
@triton.jit
def store_kvcache_kernel(key_ptr, key_stride, value_ptr, value_stride,
                         k_cache_ptr, v_cache_ptr, slot_mapping_ptr, D):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return    # padding 位置跳过
    # 从 key/value 张量读取，写入 KV Cache 对应 slot
    key = tl.load(key_ptr + idx * key_stride + tl.arange(0, D))
    tl.store(k_cache_ptr + slot * D + tl.arange(0, D), key)
```

**原理**：`slot_mapping` 记录每个 token 应写入 KV Cache 的**物理位置**。Triton 内核并行地将每个 token 的 K/V 写入对应 slot，无需连续存储。

#### Attention Forward

```python
def forward(self, q, k, v):
    # 1. 将 K/V 写入 KV Cache
    store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

    if context.is_prefill:
        # 2a. Prefill: 使用 flash_attn_varlen_func（支持变长序列）
        o = flash_attn_varlen_func(q, k, v, cu_seqlens_q=..., cu_seqlens_k=...)
    else:
        # 2b. Decode: 使用 flash_attn_with_kvcache（从 KV Cache 中读取）
        o = flash_attn_with_kvcache(q, k_cache, v_cache, cache_seqlens=..., block_table=...)
```

- **Prefill**：有 prefix cache 时，Q 可能比 K 短（已缓存的 token 不需要重新计算 Q），此时直接从 KV Cache 块表中读取
- **Decode**：每次只有一个新 token 的 Q，通过 `block_table` 索引 PagedAttention 的物理块

### 5.2 Linear — 张量并行线性层

文件：[linear.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/linear.py)

实现了 **Megatron-LM** 风格的张量并行：

| 类 | 并行方式 | 用途 |
|------|------|------|
| `ColumnParallelLinear` | 按**输出维度**切分权重 | QKV 投影、Gate/Up 投影 |
| `RowParallelLinear` | 按**输入维度**切分权重 + AllReduce | O 投影、Down 投影 |
| `QKVParallelLinear` | Q/K/V 三组按头数切分后合并 | 注意力层的 QKV 合并投影 |
| `MergedColumnParallelLinear` | 多个输出合并后列切分 | Gate+Up 合并投影 |

**Column Parallel** 的权重加载：
```python
def weight_loader(self, param, loaded_weight):
    shard_size = param.data.size(0)
    start_idx = tp_rank * shard_size
    loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
    param.data.copy_(loaded_weight)
```

**Row Parallel** 的前向（含 AllReduce）：
```python
def forward(self, x):
    y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
    if self.tp_size > 1:
        dist.all_reduce(y)   # 汇总所有 GPU 的部分结果
    return y
```

### 5.3 RotaryEmbedding — 旋转位置编码

文件：[rotary_embedding.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/rotary_embedding.py)

RoPE 通过旋转矩阵将位置信息编码到 Q/K 中：

```python
# 预计算频率矩阵
inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2) / dim))
freqs = torch.einsum("i,j -> ij", positions, inv_freq)
cos, sin = freqs.cos(), freqs.sin()

# 应用旋转：将向量拆成两半，交叉旋转
def apply_rotary_emb(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1)
```

> [!NOTE]
> 使用 `@torch.compile` 装饰器优化，且通过 `@lru_cache` 确保全局只创建一个 RoPE 实例。

### 5.4 RMSNorm — 归一化

文件：[layernorm.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/layernorm.py)

与 LayerNorm 不同，RMSNorm **不减均值**，只除以 RMS：

```python
var = x.pow(2).mean(dim=-1, keepdim=True)
x = x * torch.rsqrt(var + eps) * weight
```

提供 `add_rms_forward` 变体：将残差加法与 RMSNorm 融合，减少显存读写。

### 5.5 其他 Layers

- **SiluAndMul** ([activation.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/activation.py))：`SiLU(gate) * up`，用于 FFN 的 GLU 结构
- **Sampler** ([sampler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/sampler.py))：温度采样 + Gumbel-Max 技巧（`argmax(probs / Exp(1))`），避免显式 multinomial
- **VocabParallelEmbedding** / **ParallelLMHead** ([embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py))：词表按 TP 切分的嵌入层和输出头

---

## 六、模型层 — Qwen3

文件：[qwen3.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/models/qwen3.py)

标准 Decoder-only Transformer 结构：

```mermaid
graph TD
    Input["input_ids"] --> Embed["VocabParallelEmbedding"]
    Embed --> Layer1["DecoderLayer × N"]
    Layer1 --> Norm["RMSNorm"]
    Norm --> Head["ParallelLMHead → logits"]

    subgraph "DecoderLayer"
        LN1["input_layernorm (RMSNorm)"] --> Attn["Qwen3Attention"]
        Attn --> LN2["post_attn_layernorm (RMSNorm)"]
        LN2 --> MLP["Qwen3MLP (Gate+Up → SiLU*Mul → Down)"]
    end
```

**权重映射**：通过 `packed_modules_mapping` 将 HuggingFace 的 `q_proj/k_proj/v_proj` 映射到合并的 `qkv_proj`，`gate_proj/up_proj` 映射到合并的 `gate_up_proj`。

---

## 七、工具模块

### 7.1 Context（[context.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/utils/context.py)）

全局单例，在每步推理前由 `set_context` 设置，各层通过 `get_context()` 获取当前批次的元信息（是否 prefill、cu_seqlens、slot_mapping、block_tables 等）。

### 7.2 Loader（[loader.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/utils/loader.py)）

从 safetensors 文件加载权重，核心逻辑：
1. 遍历所有 `.safetensors` 文件
2. 对于 `packed_modules_mapping` 中的权重（如 `q_proj`），重定向到合并参数（如 `qkv_proj`）并传入 `shard_id`
3. 调用参数上的 `weight_loader` 方法完成 TP 切分加载

---

## 八、完整推理流程总结

```mermaid
sequenceDiagram
    participant User
    participant Engine as LLMEngine
    participant Sched as Scheduler
    participant BM as BlockManager
    participant MR as ModelRunner
    participant Model as Qwen3

    User->>Engine: generate(prompts)
    Engine->>Sched: add(Sequence) × N

    loop 直到所有序列完成
        Engine->>Sched: schedule()
        alt Prefill（有新请求）
            Sched->>BM: allocate blocks（含 prefix cache 检测）
            Sched-->>Engine: seqs, is_prefill=True
        else Decode（继续生成）
            Sched->>BM: may_append block
            Sched-->>Engine: seqs, is_prefill=False
        end

        Engine->>MR: run(seqs, is_prefill)
        MR->>MR: prepare inputs + set_context
        alt Prefill 或 enforce_eager
            MR->>Model: model(input_ids, positions)
        else Decode + CUDA Graph
            MR->>MR: graph.replay()
        end
        MR->>MR: sampler(logits, temperatures)
        MR-->>Engine: token_ids

        Engine->>Sched: postprocess(seqs, token_ids)
        Sched->>Sched: 检查 EOS / max_tokens → 标记完成
    end

    Engine-->>User: [{"text": "...", "token_ids": [...]}]
```

---

## 九、关键设计亮点总结

| 设计 | 实现方式 | 效果 |
|------|----------|------|
| **PagedAttention** | BlockManager 分块管理 KV Cache | 消除显存碎片，支持更大 batch |
| **Prefix Caching** | xxhash 链式哈希 + 引用计数 | 相同前缀的 prompt 共享 KV Cache |
| **Continuous Batching** | Scheduler 的 prefill 优先 + 抢占 | 高 GPU 利用率 |
| **CUDA Graph** | 为不同 BS 预录 graph | 减少 decode 的 kernel launch 开销 |
| **Tensor Parallelism** | Column/Row Parallel + NCCL AllReduce | 多 GPU 线性扩展 |
| **Triton Kernel** | KV Cache 写入内核 | 高效的分散写入 |
| **torch.compile** | RoPE、RMSNorm、Sampler、SiluAndMul | 算子融合，减少显存操作 |
| **序列化优化** | Sequence 的 `__getstate__` | 跨进程传输时减少数据量 |
