# KV Cache 深度解析 —— 结合 nano-vllm 源码

> 本报告从零开始讲解 KV Cache 的原理，并结合 nano-vllm 的实际代码，帮助初学者理解从"为什么需要 KV Cache"到"PagedAttention 如何管理 KV Cache"的完整链路。

---

## 1. 从注意力机制说起：为什么需要 KV Cache？

### 1.1 注意力的基本公式

Transformer 的核心是**自注意力机制（Self-Attention）**：

```
Attention(Q, K, V) = softmax(Q × K^T / √d) × V
```

其中：
- **Q（Query）**：当前 token 想要"查询"的信息
- **K（Key）**：每个 token 提供的"索引标签"
- **V（Value）**：每个 token 提供的"实际内容"

直观理解：**Q 问问题，K 提供目录，V 提供答案**。

### 1.2 自回归生成的问题

LLM 生成文本是**逐 token 进行的（自回归）**：

```
步骤 1: 输入 "我"       → 生成 "喜"
步骤 2: 输入 "我喜"     → 生成 "欢"
步骤 3: 输入 "我喜欢"   → 生成 "你"
```

**问题**：在步骤 3 中，计算注意力时，"我" 和 "喜" 和 "欢" 的 K 和 V 与步骤 2 中完全相同，但却被**重新计算了一遍**。

```mermaid
graph LR
    subgraph "步骤 2"
        A1["我 → 计算 K₁,V₁"] --> A2["喜 → 计算 K₂,V₂"]
    end
    subgraph "步骤 3（无 Cache）"
        B1["我 → 重算 K₁,V₁ ❌"] --> B2["喜 → 重算 K₂,V₂ ❌"] --> B3["欢 → 计算 K₃,V₃ ✅"]
    end
    style B1 fill:#ff6b6b
    style B2 fill:#ff6b6b
```

### 1.3 KV Cache 的核心思想

**KV Cache 就是把每步计算过的 K 和 V 缓存起来，下一步直接复用**：

```mermaid
graph LR
    subgraph "步骤 3（有 Cache）"
        C1["Cache 中取 K₁,V₁ ✅"] --> C2["Cache 中取 K₂,V₂ ✅"] --> C3["欢 → 只计算 K₃,V₃"]
    end
    style C1 fill:#51cf66
    style C2 fill:#51cf66
```

| | 无 KV Cache | 有 KV Cache |
|---|---|---|
| 步骤 N 的计算量 | 计算所有 N 个 token 的 K,V | 只计算 1 个新 token 的 K,V |
| 时间复杂度 | O(N²) | O(N) |
| 代价 | 无额外显存 | 需要额外显存存储 Cache |

这就是推理分为两个阶段的原因：

```mermaid
graph LR
    A["Prefill 阶段"] -->|生成 Cache| B["Decode 阶段"]
    A -.- A1["一次性处理所有 prompt token\n计算它们的 K,V 并存入 Cache"]
    B -.- B1["每步只输入 1 个新 token\n计算它的 K,V 并追加到 Cache\n从 Cache 中读取历史 K,V 做注意力"]
```

---

## 2. KV Cache 在 nano-vllm 中的生命周期

下面我们跟踪一个请求在 nano-vllm 中的完整 KV Cache 生命周期：

```mermaid
sequenceDiagram
    participant User as 用户请求
    participant Engine as LLMEngine
    participant Sched as Scheduler
    participant BM as BlockManager
    participant MR as ModelRunner
    participant Attn as Attention 层

    User->>Engine: generate("你好世界")
    Engine->>Sched: add(Sequence)

    Note over Engine: === Prefill 阶段 ===
    Engine->>Sched: schedule()
    Sched->>BM: allocate(seq) 分配 Block
    BM-->>Sched: block_table = [5, 12]
    Sched-->>Engine: (seqs, is_prefill=True)
    Engine->>MR: run(seqs, is_prefill=True)
    MR->>MR: prepare_prefill() 计算 slot_mapping
    MR->>Attn: forward(Q, K, V)
    Attn->>Attn: store_kvcache(K, V, slot_mapping)
    Note over Attn: 写入 KV Cache
    Attn->>Attn: flash_attn_varlen_func(Q, K, V)
    Attn-->>MR: 注意力输出
    MR-->>Engine: token_id

    Note over Engine: === Decode 阶段（循环）===
    Engine->>Sched: schedule()
    Sched->>BM: may_append(seq) 可能追加 Block
    Sched-->>Engine: (seqs, is_prefill=False)
    Engine->>MR: run(seqs, is_prefill=False)
    MR->>MR: prepare_decode() 计算 slot_mapping
    MR->>Attn: forward(Q_new, K_new, V_new)
    Attn->>Attn: store_kvcache(K_new, V_new, slot_mapping)
    Note over Attn: 追加到 KV Cache
    Attn->>Attn: flash_attn_with_kvcache(Q, KV Cache)
    Note over Attn: 从 Cache 读取所有历史 KV
    Attn-->>MR: 注意力输出
    MR-->>Engine: token_id

    Note over Engine: 序列完成
    Engine->>Sched: postprocess()
    Sched->>BM: deallocate(seq) 释放 Block
```

---

## 3. KV Cache 的物理存储

### 3.1 KV Cache 张量的分配

KV Cache 是一个巨大的预分配张量，在 [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) 的 `allocate_kv_cache()` 中创建：

```python
# model_runner.py - allocate_kv_cache()

# KV Cache 的形状：[2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
self.kv_cache = torch.empty(
    2,                             # 0 = K Cache, 1 = V Cache
    hf_config.num_hidden_layers,   # Transformer 层数（如 32 层）
    config.num_kvcache_blocks,     # Block 总数（由显存决定）
    self.block_size,               # 每个 Block 的 token 容量（256）
    num_kv_heads,                  # KV 头数（GQA 中通常 < Q 头数）
    head_dim                       # 每个头的维度（如 128）
)
```

然后将每层 Attention 的 `k_cache` / `v_cache` 绑定到这个大张量的切片：

```python
# 将每层 Attention 绑定到 KV Cache 的对应层
for module in self.model.modules():
    if hasattr(module, "k_cache"):
        module.k_cache = self.kv_cache[0, layer_id]  # K cache
        module.v_cache = self.kv_cache[1, layer_id]  # V cache
        layer_id += 1
```

> [!TIP]
> 所有层的 KV Cache 共享同一个大张量，通过切片索引而非独立分配。这样做的好处是只需一次 `torch.empty` 调用，减少显存碎片。

### 3.2 显存计算

KV Cache 能分配多少 Block，取决于剩余显存：

```python
# 每个 Block 的字节数
block_bytes = 2 × num_layers × block_size × num_kv_heads × head_dim × dtype_size
#             K+V    32层       256个token     8个头        128维     2字节(bf16)
# 例如 Qwen3-7B: 2 × 32 × 256 × 8 × 128 × 2 = 32 MB / Block

# 可用 Block 数
num_blocks = (GPU总显存 × 0.9 − 模型权重 − 计算峰值) / block_bytes
```

### 3.3 直观展示：KV Cache 在显存中的布局

```
GPU 显存（如 80GB A100）
┌─────────────────────────────────────────────────────┐
│                  模型权重（~14 GB）                    │
├─────────────────────────────────────────────────────┤
│              计算中间结果（~2 GB 峰值）                 │
├─────────────────────────────────────────────────────┤
│                                                     │
│               KV Cache（~56 GB）                     │
│  ┌──────────┬──────────┬──────────┬───── ···        │
│  │ Block 0  │ Block 1  │ Block 2  │                 │
│  │ 256 tok  │ 256 tok  │ 256 tok  │                 │
│  │ 32层 KV  │ 32层 KV  │ 32层 KV  │                 │
│  └──────────┴──────────┴──────────┴───── ···        │
│                                                     │
├─────────────────────────────────────────────────────┤
│                预留空间（10%）                         │
└─────────────────────────────────────────────────────┘
```

---

## 4. KV Cache 的写入：slot_mapping 机制

### 4.1 问题：如何写入正确的位置？

KV Cache 被分成了若干 Block，每个序列通过 `block_table`（页表）映射到不同的物理 Block。新计算的 K/V 向量需要写入正确的物理位置。

**slot_mapping** 就是解决这个问题的桥梁 —— 它告诉每个 token："你应该把 KV 写到 Cache 的第几个 slot"。

```
slot = block_id × block_size + block 内偏移

例如：block_table = [5, 12]，block_size = 256
token 0~255  → slot 5×256+0 ~ 5×256+255   (Block 5)
token 256~511 → slot 12×256+0 ~ 12×256+255  (Block 12)
```

### 4.2 Prefill 阶段的 slot_mapping 构建

在 [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) 的 `prepare_prefill()` 中：

```python
# model_runner.py - prepare_prefill()

for seq in seqs:
    for i in range(seq.num_cached_blocks, seq.num_blocks):
        # 每个 Block 的起始 slot
        start = seq.block_table[i] * self.block_size
        if i != seq.num_blocks - 1:
            end = start + self.block_size           # 完整 Block
        else:
            end = start + seq.last_block_num_tokens  # 最后一个不满的 Block
        slot_mapping.extend(list(range(start, end)))
```

图解：

```
序列: "你好世界，我是AI" (8个token)
block_table = [5, 12]，block_size = 4（为简化，用4代替256）

Block 5 (物理位置 20~23):    Block 12 (物理位置 48~51):
   slot 20: "你" 的 KV         slot 48: "我" 的 KV
   slot 21: "好" 的 KV         slot 49: "是" 的 KV
   slot 22: "世" 的 KV         slot 50: "A" 的 KV
   slot 23: "界" 的 KV         slot 51: "I" 的 KV

slot_mapping = [20, 21, 22, 23, 48, 49, 50, 51]
```

### 4.3 Decode 阶段的 slot_mapping

Decode 每步只有 1 个新 token，所以 slot_mapping 只有 1 个元素：

```python
# model_runner.py - prepare_decode()

for seq in seqs:
    # 新 token 的 slot = 最后一个 Block 的起始 + Block 内偏移
    slot_mapping.append(
        seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
    )
```

### 4.4 Triton Kernel 执行写入

[attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) 中的 Triton kernel 根据 slot_mapping 将 KV 写入 Cache：

```python
# attention.py - store_kvcache_kernel (Triton GPU kernel)

@triton.jit
def store_kvcache_kernel(key_ptr, key_stride, value_ptr, value_stride,
                          k_cache_ptr, v_cache_ptr, slot_mapping_ptr, D):
    idx = tl.program_id(0)    # 第 idx 个 token（N 个 token 并行执行 N 个 program）

    slot = tl.load(slot_mapping_ptr + idx)   # 读取目标 slot
    if slot == -1: return                     # -1 = padding，跳过

    # 从 Key/Value 读取第 idx 个 token 的 KV 向量
    key = tl.load(key_ptr + idx * key_stride + tl.arange(0, D))
    value = tl.load(value_ptr + idx * value_stride + tl.arange(0, D))

    # 写入 KV Cache 的第 slot 行
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)
```

> [!NOTE]
> 为什么用 Triton 而不是 PyTorch 原生操作？因为 `cache[slot_mapping] = key` 这种**散列写入（scatter）**在 PyTorch 中效率不高（需要原子操作），而 Triton 可以直接操作 GPU 内存，每个 token 独立写入自己的 slot，无冲突。

---

## 5. KV Cache 的读取：注意力计算

### 5.1 Prefill 阶段

Prefill 时所有 token 的 K/V 都是当前刚计算的（还没有历史 Cache），直接用 Flash Attention：

```python
# attention.py - Attention.forward()

if context.is_prefill:
    if context.block_tables is not None:
        # 有 Prefix Cache 命中：从 KV Cache 中读取完整 K/V
        k, v = k_cache, v_cache
    # 变长 Flash Attention
    o = flash_attn_varlen_func(q, k, v,
        cu_seqlens_q=..., cu_seqlens_k=...,
        causal=True, block_table=...)
```

### 5.2 Decode 阶段

Decode 时只有 1 个新的 Q token，需要 attend 到 Cache 中的所有历史 KV：

```python
else:
    # Decode：Q shape = [batch, 1, heads, dim]
    # 通过 block_table 索引分散在各个 Block 中的 KV
    o = flash_attn_with_kvcache(
        q.unsqueeze(1),         # 新的 Q [batch, 1, heads, dim]
        k_cache, v_cache,        # 整个 KV Cache
        cache_seqlens=...,       # 每个序列的长度（决定读取多少 KV）
        block_table=...,         # 页表（告诉 Flash Attn 从哪些 Block 读）
        causal=True
    )
```

图解 Decode 阶段的注意力：

```
Q (新 token):  [Q₈]

KV Cache (通过 block_table 索引):
  Block 5:  [K₁,V₁] [K₂,V₂] [K₃,V₃] [K₄,V₄]
  Block 12: [K₅,V₅] [K₆,V₆] [K₇,V₇] [K₈,V₈ ← 刚写入]

注意力计算:
  score_i = Q₈ · K_i / √d    (i = 1..8)
  weight_i = softmax(score_i)
  output = Σ weight_i × V_i
```

---

## 6. PagedAttention：像操作系统一样管理 KV Cache

### 6.1 为什么需要 PagedAttention？

**没有 PagedAttention 时**（传统方式）：

```
GPU 显存:
┌──────────────────────────────────────────┐
│ Seq 1 KV (max_len=4096) ████░░░░░░░░░░  │ ← 预分配 4096，实际只用了 500
│ Seq 2 KV (max_len=4096) ██████████░░░░  │ ← 预分配 4096，实际只用了 2000
│ Seq 3 KV (max_len=4096) █░░░░░░░░░░░░░  │ ← 预分配 4096，实际只用了 100
│ //////////////////////// 碎片 ////////////│ ← 无法利用
│ ❌ 新请求无法分配！                        │
└──────────────────────────────────────────┘
浪费率: (4096×3 - 2600) / (4096×3) = 78.8% 😱
```

**有 PagedAttention 时**：

```
GPU 显存:
┌──────────────────────────────────────────┐
│ Block 0 [Seq1] │ Block 1 [Seq2] │ Block 2 [Seq2] │
│ Block 3 [Seq1] │ Block 4 [Seq3] │ Block 5 [Seq2] │
│ Block 6 [空闲] │ Block 7 [空闲] │ Block 8 [空闲] │
│ Block 9 [空闲] │ Block 10[空闲] │ Block 11[空闲] │
└──────────────────────────────────────────┘
Seq 1 block_table = [0, 3]          ← 按需分配 2 个 Block
Seq 2 block_table = [1, 2, 5]       ← 按需分配 3 个 Block
Seq 3 block_table = [4]             ← 按需分配 1 个 Block
空闲 Block: 6 个                     ← 随时可以分配给新请求！
```

### 6.2 Block 与 block_table 的类比

| 操作系统概念 | PagedAttention 对应 |
|---|---|
| 物理内存页（4KB） | KV Cache Block（256 tokens） |
| 虚拟地址空间 | 序列的逻辑 token 位置 |
| 页表（Page Table） | block_table 数组 |
| 缺页（Page Fault） | decode 时需要新 Block |
| 页面回收 | 序列完成时释放 Block |

### 6.3 BlockManager 的核心数据结构

在 [block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py) 中：

```python
class Block:
    block_id: int          # 物理 Block 编号
    ref_count: int         # 引用计数（Prefix Cache 共享时 > 1）
    hash: int              # 内容哈希（用于缓存匹配）
    token_ids: list[int]   # Block 中存储的 token 内容

class BlockManager:
    blocks: list[Block]              # 所有物理 Block
    free_block_ids: deque[int]       # 空闲 Block 队列
    used_block_ids: set[int]         # 已使用 Block 集合
    hash_to_block_id: dict[int,int]  # 哈希 → Block ID（Prefix Cache）
```

### 6.4 Block 分配流程（allocate）

当新序列进入 Prefill 时，调用 `block_manager.allocate(seq)`：

```python
# block_manager.py - allocate()

def allocate(self, seq):
    h = -1              # 链式哈希前缀
    cache_miss = False   # 一旦 miss，后续全 miss

    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        # 只有填满的 Block 才计算哈希
        h = compute_hash(token_ids, h) if len(token_ids) == block_size else -1

        block_id = hash_to_block_id.get(h, -1)
        if block_id == -1 or blocks[block_id].token_ids != token_ids:
            cache_miss = True

        if cache_miss:
            block_id = free_block_ids[0]      # ← 分配新 Block
            block = _allocate_block(block_id)
        else:
            seq.num_cached_tokens += block_size  # ← 缓存命中！
            block.ref_count += 1

        seq.block_table.append(block_id)
```

### 6.5 Decode 时的 Block 追加（may_append）

Decode 每步生成 1 个 token，大部分时候当前 Block 还有空间，不需要分配新 Block。只有当 token 跨越 Block 边界时才需要：

```python
# block_manager.py - may_append()

def may_append(self, seq):
    if len(seq) % block_size == 1:
        # 新 token 是新 Block 的第一个 → 分配新 Block
        _allocate_block(free_block_ids[0])
        block_table.append(new_block_id)

    elif len(seq) % block_size == 0:
        # 当前 Block 刚好填满 → 计算哈希（用于 Prefix Cache）
        h = compute_hash(token_ids, prefix_hash)
        last_block.update(h, token_ids)
        hash_to_block_id[h] = block_id
```

图解 3 种情况：

```
block_size = 4

情况 1: len(seq) % 4 == 1 → 需要新 Block
  Block A: [t1, t2, t3, t4]   Block B: [t5 ← 新分配]
  block_table: [A] → [A, B]

情况 2: len(seq) % 4 == 0 → Block 刚填满，计算哈希
  Block A: [t1, t2, t3, t4 ← 填满!]
  → 计算 hash([t1,t2,t3,t4])，注册到 hash_to_block_id

情况 3: 其他 → 不需要操作
  Block A: [t1, t2, t3 ← 还有空间]
```

---

## 7. Prefix Caching：复用相同前缀的 KV Cache

### 7.1 动机

很多请求共享相同的**系统提示词（System Prompt）**：

```
请求 1: "你是一个助手。请回答：什么是Python？"
请求 2: "你是一个助手。请回答：什么是Java？"
请求 3: "你是一个助手。请回答：什么是Go？"
         ^^^^^^^^^^^^^^^^
         相同的前缀！每次都重新计算 KV 很浪费
```

Prefix Caching 让这些请求**共享前缀部分的 KV Cache Block**。

### 7.2 链式哈希

为了检测两个 Block 的内容是否真正匹配（不仅内容相同，前缀也必须相同），使用**链式哈希**：

```python
# block_manager.py - compute_hash()

def compute_hash(token_ids, prefix=-1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))  # 加入前一个 Block 的哈希
    h.update(np.array(token_ids).tobytes())       # 加入当前 Block 的内容
    return h.intdigest()
```

```
Block 0: hash₀ = H(tokens₀)
Block 1: hash₁ = H(hash₀ || tokens₁)      ← 包含 Block 0 的哈希
Block 2: hash₂ = H(hash₁ || tokens₂)      ← 包含 Block 0+1 的哈希
```

> [!IMPORTANT]
> 链式哈希保证：**只有当所有前缀 Block 的内容都完全相同时，哈希才匹配**。仅靠单个 Block 内容相同是不够的（同样的 token 出现在不同位置，其 KV 值完全不同）。

### 7.3 Prefix Cache 命中时的 Prefill 优化

缓存命中的 Block 不需要重新计算 Q，但注意力需要读取完整的 KV。这导致 Q 长度 < K 长度：

```
原始序列:      [系统提示 256 tokens] [用户问题 50 tokens]
                ←── 缓存命中 ──→    ←── 需要计算 ──→

cu_seqlens_q = [0, 50]          ← Q 只包含未缓存的 50 个 token
cu_seqlens_k = [0, 306]         ← K 包含所有 306 个 token

slot_mapping = [slot₂₅₆ ... slot₃₀₅]   ← 只写入未缓存部分的 slot
```

在 Attention 层中：

```python
if context.is_prefill and context.block_tables is not None:
    # 有 Prefix Cache：Q 只有需新算的部分，K/V 从 Cache 中读完整序列
    k, v = k_cache, v_cache    # ← 切换到从 Cache 读取
    o = flash_attn_varlen_func(q, k, v,
        cu_seqlens_q=...,   # Q 长度（较短）
        cu_seqlens_k=...,   # K 长度（较长，包含缓存部分）
        block_table=...,    # 告诉 Flash Attn 从哪些 Block 读 KV
    )
```

### 7.4 引用计数与 Block 共享

当多个序列共享同一个 Block 时，使用**引用计数（ref_count）**管理：

```
Seq 1: block_table = [5, 12, 3]    → Block 5 ref_count = 2
Seq 2: block_table = [5, 12, 7]    → Block 12 ref_count = 2
                     ^^^^^^^^^^^^
                     共享前缀的 2 个 Block

Seq 1 完成后:
  Block 5 ref_count: 2 → 1 (不释放，还有 Seq 2 在用)
  Block 12 ref_count: 2 → 1
  Block 3 ref_count: 1 → 0 (释放！加入 free_block_ids)
```

---

## 8. KV Cache 与 CUDA Graph 的配合

### 8.1 CUDA Graph 中的 KV Cache

CUDA Graph 一旦录制完成，所有张量的地址就固定了。但每步 Decode 的 `slot_mapping`、`block_tables` 等都不同。

解决方案：预分配固定的缓冲区，每步执行前将实际数据拷贝到缓冲区中：

```python
# model_runner.py - run_model() (CUDA Graph 路径)

# 将本步的 slot_mapping 拷贝到 graph 的固定缓冲区
graph_vars["slot_mapping"].fill_(-1)          # 先清空（-1 = 无效 slot）
graph_vars["slot_mapping"][:bs] = context.slot_mapping   # 拷贝实际数据

graph_vars["block_tables"][:bs, :n] = context.block_tables  # 拷贝 block_table

graph.replay()   # 执行录制的计算图
```

> [!NOTE]
> 超出实际 batch size 的 slot_mapping 填 -1，Triton kernel 中遇到 -1 会跳过写入（`if slot == -1: return`），从而安全处理 padding。

---

## 9. 总结：KV Cache 的完整数据流

```mermaid
flowchart TB
    subgraph "一次性初始化"
        A[allocate_kv_cache] --> B["创建大张量\n[2, layers, blocks, block_size, heads, dim]"]
        B --> C["每层 Attention 绑定\nk_cache = kv_cache[0, layer]\nv_cache = kv_cache[1, layer]"]
    end

    subgraph "每步 Prefill"
        D[BlockManager.allocate] --> E["分配 Block\n构建 block_table"]
        E --> F["prepare_prefill\n计算 slot_mapping"]
        F --> G["store_kvcache\n(Triton Kernel)\nK,V → Cache[slot]"]
        G --> H["flash_attn_varlen\n从刚写入的 KV 计算注意力"]
    end

    subgraph "每步 Decode"
        I[BlockManager.may_append] --> J["可能追加 Block"]
        J --> K["prepare_decode\n计算 1 个 slot"]
        K --> L["store_kvcache\n新 K,V → Cache[slot]"]
        L --> M["flash_attn_with_kvcache\n从 block_table 索引读取历史 KV"]
    end

    subgraph "序列完成"
        N[BlockManager.deallocate] --> O["释放 Block\nref_count -= 1\n为 0 时回收"]
    end

    A -.-> D
    D -.-> I
    I -.-> N
```

| 概念 | 作用 | 代码位置 |
|------|------|----------|
| KV Cache 大张量 | 存储所有层所有序列的 K/V 向量 | [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) `allocate_kv_cache()` |
| Block | KV Cache 的最小分配单位（256 tokens） | [block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py) `Block` 类 |
| block_table | 序列到物理 Block 的映射（页表） | [sequence.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/sequence.py) `Sequence.block_table` |
| slot_mapping | token 到 Cache 写入位置的映射 | [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) `prepare_prefill/decode()` |
| store_kvcache | GPU 并行写入 KV Cache | [attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) Triton kernel |
| flash_attn_with_kvcache | 从 paged KV Cache 读取并计算注意力 | [attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) `Attention.forward()` |
| Prefix Cache | 通过链式哈希复用相同前缀的 Block | [block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py) `allocate()` |
| BlockManager | 管理 Block 的分配、释放、缓存匹配 | [block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py) `BlockManager` 类 |
