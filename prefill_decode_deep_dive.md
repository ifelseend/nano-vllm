# Prefill 与 Decode 深度解析 —— 结合 nano-vllm 源码

> 本报告从零开始讲解 LLM 推理的两个核心阶段 —— Prefill（预填充）和 Decode（解码），并结合 nano-vllm 的实际代码，帮助初学者理解它们的差异、优化策略和协作方式。

---

## 1. 一个生成请求的完整旅程

当你向 LLM 发送 "请用 Python 写一个快排" 时，推理引擎会把整个过程分成两个截然不同的阶段：

```mermaid
graph LR
    A["用户输入\n'请用 Python 写一个快排'\n(12 个 token)"] --> B["Prefill 阶段\n一次性处理 12 个 token\n建立 KV Cache"]
    B -->|生成第 1 个 token| C["Decode 阶段\n每步 1 个 token\n循环直到结束"]
    C -->|"def "| C
    C -->|"quick"| C
    C -->|"_sort"| C
    C -->|"..."| C
    C -->|EOS| D["生成完毕"]

    style B fill:#4dabf7,color:#fff
    style C fill:#51cf66,color:#fff
```

| | Prefill（预填充） | Decode（解码） |
|---|---|---|
| **做什么** | 处理用户输入的 prompt | 逐个生成新 token |
| **输入** | 所有 prompt token（批量） | 上一步生成的 1 个 token |
| **输出** | 第 1 个生成的 token + 完整 KV Cache | 下一个 token |
| **执行次数** | 1 次 | 重复 N 次（直到生成完毕） |
| **计算特点** | 计算密集（compute-bound） | 内存带宽密集（memory-bound） |

---

## 2. 为什么要分两个阶段？

### 2.1 根本原因：因果注意力（Causal Attention）

LLM 使用**因果注意力**：每个 token 只能看到它之前的 token，不能看到之后的。这意味着生成是**自回归的** —— 必须先生成 token₁，才能生成 token₂。

```
位置 1: 注意力范围 = [1]
位置 2: 注意力范围 = [1, 2]
位置 3: 注意力范围 = [1, 2, 3]
位置 4: 注意力范围 = [1, 2, 3, 4]
```

但 prompt 中的 token **不需要自回归** —— 它们是已知的！所以可以一次性并行处理。

### 2.2 Prefill：并行处理已知内容

Prompt 的所有 token 都是已知的，不需要等前一个的结果，可以**并行计算**：

```
Prefill: 同时处理 12 个 token
         ┌─ token 1 ─┐
         ├─ token 2 ─┤
         ├─ token 3 ─┤
GPU 并行  ├─ token 4 ─┤  → 一次矩阵乘法搞定
         ├─ ...      ─┤
         └─ token 12 ─┘
```

### 2.3 Decode：串行生成新内容

生成新 token 必须等上一个 token 出来才能继续，**天然串行**：

```
Decode:  逐个生成
  步骤 1: [所有 prompt] → 生成 "def"
  步骤 2: [..., "def"]  → 生成 " quick"
  步骤 3: [..., "quick"] → 生成 "_sort"
  ...
```

### 2.4 计算特性的差异

```mermaid
graph TB
    subgraph "Prefill — 计算密集型"
        P1["大矩阵乘法\n[N×H] @ [H×H]\nN=prompt长度, H=hidden_size"]
        P2["GPU 计算单元满载运行\n瓶颈在算力（FLOPS）"]
        P1 --> P2
    end
    subgraph "Decode — 内存带宽密集型"
        D1["小矩阵乘法\n[1×H] @ [H×H]\n但要读取完整的模型权重"]
        D2["GPU 计算单元大量闲置\n瓶颈在显存带宽（GB/s）"]
        D1 --> D2
    end
```

**通俗比喻**：
- **Prefill** 像在食堂做 100 份同样的饭 —— 大锅大灶，效率很高
- **Decode** 像每次只做 1 份饭 —— 每次都要打开冰箱（读权重）、加热锅（启动 kernel），做完就等下一份

---

## 3. 代码中的全局入口：step()

在 [llm_engine.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/llm_engine.py) 的 `step()` 方法中，Prefill 和 Decode 的分支是由调度器决定的：

```python
# llm_engine.py - step()

def step(self):
    # 1. 调度器决定：本步是 Prefill 还是 Decode？
    seqs, is_prefill = self.scheduler.schedule()
    #                  ^^^^^^^^^^
    #                  True = Prefill, False = Decode

    # 2. 不管哪种阶段，都调用同一个 run()，只是输入准备方式不同
    token_ids = self.model_runner.call("run", seqs, is_prefill)

    # 3. 后处理：追加 token，检查是否结束
    self.scheduler.postprocess(seqs, token_ids)
```

而 `generate()` 方法就是不断调用 `step()` 直到所有序列完成：

```python
# llm_engine.py - generate()

def generate(self, prompts, sampling_params):
    for prompt in prompts:
        self.add_request(prompt, sp)    # 加入调度队列

    while not self.is_finished():
        output, num_tokens = self.step()    # 反复执行单步推理
        # num_tokens > 0 → Prefill（处理了多个 token）
        # num_tokens < 0 → Decode（|num_tokens| = batch_size）
```

---

## 4. 调度器如何选择 Prefill 或 Decode？

[scheduler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/scheduler.py) 中的 `schedule()` 方法实现了 **Prefill 优先**策略：

```python
# scheduler.py - schedule()

def schedule(self):
    # ====== 阶段 1：先尝试 Prefill ======
    while self.waiting and num_seqs < self.max_num_seqs:
        seq = self.waiting[0]
        # 检查资源：token 数不超限 + 有足够的 KV Cache Block
        if num_batched_tokens + len(seq) > max_num_batched_tokens \
           or not self.block_manager.can_allocate(seq):
            break
        # 资源足够 → 调度这个序列做 Prefill
        self.block_manager.allocate(seq)    # 分配 KV Cache Block
        seq.status = RUNNING
        self.waiting.popleft()
        self.running.append(seq)
        scheduled_seqs.append(seq)

    if scheduled_seqs:
        return scheduled_seqs, True     # ← Prefill!

    # ====== 阶段 2：没有新请求，做 Decode ======
    while self.running and num_seqs < self.max_num_seqs:
        seq = self.running.popleft()
        # 确保有 Block 写入新 token 的 KV
        while not self.block_manager.can_append(seq):
            self.preempt(self.running.pop())   # Block 不够就抢占
        self.block_manager.may_append(seq)
        scheduled_seqs.append(seq)

    return scheduled_seqs, False        # ← Decode!
```

调度决策流程图：

```mermaid
flowchart TD
    A[schedule 开始] --> B{waiting 队列\n有新请求？}
    B -->|是| C{资源足够？\ntoken数 + Block数}
    C -->|是| D["调度为 Prefill\n分配 KV Cache Block\n返回 is_prefill=True"]
    C -->|否| E{running 队列\n有正在生成的？}
    B -->|否| E
    E -->|是| F{有 Block 追加\n新 token 的 KV？}
    F -->|是| G["调度为 Decode\n返回 is_prefill=False"]
    F -->|否| H["抢占最晚加入的序列\n释放其 Block"]
    H --> F
    E -->|否| I[所有序列完成]

    style D fill:#4dabf7,color:#fff
    style G fill:#51cf66,color:#fff
    style H fill:#ff6b6b,color:#fff
```

> [!IMPORTANT]
> **Prefill 优先**意味着：只要有新请求且资源足够，就先处理新请求。这让新请求能更快看到第一个输出 token（降低 TTFT，Time To First Token）。

---

## 5. 输入准备的差异

这是 Prefill 和 Decode 最核心的代码差异，在 [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) 中：

### 5.1 Prefill 的输入：打包变长序列

```python
# model_runner.py - prepare_prefill()

def prepare_prefill(self, seqs):
    input_ids = []         # 多个序列的 token 拼接在一起
    positions = []         # 每个 token 的位置索引
    cu_seqlens_q = [0]     # 累积序列长度（标记边界）
    slot_mapping = []      # 每个 token 写入 KV Cache 的位置

    for seq in seqs:
        # 跳过 Prefix Cache 命中的 token（不需要重新计算）
        input_ids.extend(seq[seq.num_cached_tokens:])
        positions.extend(range(seq.num_cached_tokens, len(seq)))

        seqlen_q = len(seq) - seq.num_cached_tokens
        cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)

        # 计算每个 token 在 KV Cache 中的写入位置
        for i in range(seq.num_cached_blocks, seq.num_blocks):
            start = seq.block_table[i] * self.block_size
            end = start + (self.block_size if i != seq.num_blocks-1
                           else seq.last_block_num_tokens)
            slot_mapping.extend(range(start, end))

    # 设置全局上下文
    set_context(True, cu_seqlens_q, cu_seqlens_k, ...)
    return input_ids, positions
```

图解 Prefill 输入：

```
3 个序列: "你好" (2 tok), "世界你好" (4 tok), "嗨" (1 tok)

拼接 (Packed) 格式:
input_ids = [你, 好, 世, 界, 你, 好, 嗨]
positions = [0,  1, 0,  1,  2, 3, 0]
              ↑ seq1    ↑ seq2      ↑ seq3

cu_seqlens_q = [0, 2, 6, 7]
                   │  │  │
                   │  │  └─ seq3 结束位置
                   │  └──── seq2 结束位置
                   └─────── seq1 结束位置

Flash Attention 根据 cu_seqlens 知道每个序列的边界，
确保 seq1 的 token 不会 attend 到 seq2 的 token。
```

### 5.2 Decode 的输入：每个序列只有 1 个 token

```python
# model_runner.py - prepare_decode()

def prepare_decode(self, seqs):
    input_ids = []       # 每个序列只取最后一个 token
    positions = []       # 位置 = 序列长度 - 1
    slot_mapping = []    # 新 token 写入 KV Cache 的位置
    context_lens = []    # 每个序列的总长度（注意力范围）

    for seq in seqs:
        input_ids.append(seq.last_token)       # 只取最后 1 个！
        positions.append(len(seq) - 1)         # 位置 = 当前长度 - 1
        context_lens.append(len(seq))          # Flash Attn 需要的注意力范围

        # 新 token 在 KV Cache 中的写入位置
        slot = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        slot_mapping.append(slot)

    set_context(False, slot_mapping=..., context_lens=..., block_tables=...)
    return input_ids, positions
```

图解 Decode 输入（3 个序列同时 decode）：

```
Seq 1: "你好世界啊" → 上一步生成了 "啊"
Seq 2: "张三你好吗是" → 上一步生成了 "是"
Seq 3: "嗨呀" → 上一步生成了 "呀"

input_ids = [啊, 是, 呀]        ← 每个序列只有 1 个 token
positions = [4,  5,  1]          ← 该 token 在序列中的位置
context_lens = [5, 6, 2]        ← 注意力需要 attend 到的总长度
```

### 5.3 核心对比

```mermaid
graph TB
    subgraph "Prefill 输入"
        PA["input_ids = 所有 prompt token 拼接\n[t₁, t₂, ..., t₁₂, t₁, t₂, ..., t₈]"]
        PB["positions = 每个 token 的位置\n[0, 1, ..., 11, 0, 1, ..., 7]"]
        PC["cu_seqlens = 序列边界\n[0, 12, 20]"]
        PD["slot_mapping = 每个 token 的缓存位置\n长度 = 总 token 数"]
    end
    subgraph "Decode 输入"
        DA["input_ids = 每个序列的最后 1 个 token\n[t₁₃, t₉]"]
        DB["positions = 当前位置\n[12, 8]"]
        DC["context_lens = 序列总长度\n[13, 9]"]
        DD["slot_mapping = 1 个新 token 的缓存位置\n长度 = batch_size"]
        DE["block_tables = 每个序列的页表\n用于从 KV Cache 读取历史"]
    end
```

---

## 6. 模型前向计算的差异

在 [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) 的 `run()` 方法中：

```python
# model_runner.py - run()

def run(self, seqs, is_prefill):
    # 1. 根据阶段选择不同的输入准备方式
    input_ids, positions = (self.prepare_prefill(seqs) if is_prefill
                            else self.prepare_decode(seqs))

    # 2. 模型前向（内部的注意力层会根据 context.is_prefill 选择不同路径）
    logits = self.run_model(input_ids, positions, is_prefill)

    # 3. 采样下一个 token
    token_ids = self.sampler(logits, temperatures).tolist()
    return token_ids
```

### 6.1 run_model 的三条路径

```python
# model_runner.py - run_model()

def run_model(self, input_ids, positions, is_prefill):
    if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
        # 路径 1: 直接执行模型（Prefill 或调试模式）
        return self.model.compute_logits(self.model(input_ids, positions))
    else:
        # 路径 2: CUDA Graph 加速执行（Decode 专用）
        bs = input_ids.size(0)
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        graph_vars["input_ids"][:bs] = input_ids      # 拷贝到缓冲区
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"][:bs] = ...
        graph.replay()                                  # 执行录制的计算图
        return self.model.compute_logits(graph_vars["outputs"][:bs])
```

```mermaid
flowchart TD
    A[run_model] --> B{is_prefill?}
    B -->|是| C["直接执行模型\n适合变长大批量输入"]
    B -->|否| D{enforce_eager\n或 batch > 512?}
    D -->|是| C
    D -->|否| E["CUDA Graph 路径\n拷贝数据到缓冲区\ngraph.replay()"]

    style C fill:#4dabf7,color:#fff
    style E fill:#51cf66,color:#fff
```

> [!TIP]
> **为什么 Prefill 不用 CUDA Graph？** 因为 Prefill 的输入长度变化很大（每个 prompt 长度不同），而 CUDA Graph 要求每次执行时的张量形状完全相同。Decode 每步只有 batch_size 个 token，适合用几个固定大小的 Graph 覆盖。

### 6.2 注意力层的差异

在 [attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) 中，同一个 `Attention.forward()` 根据阶段走不同分支：

```python
# attention.py - Attention.forward()

def forward(self, q, k, v):
    # 共同步骤：写入 KV Cache
    store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

    if context.is_prefill:
        # === Prefill 路径 ===
        # Q 和 K 长度可能不同（Prefix Cache），用变长 Flash Attention
        o = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=context.cu_seqlens_q,  # Q 的序列边界
            cu_seqlens_k=context.cu_seqlens_k,  # K 的序列边界
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            causal=True,                         # 因果注意力掩码
            block_table=context.block_tables,    # Prefix Cache 时需要
        )
    else:
        # === Decode 路径 ===
        # 每个序列只有 1 个新 Q，读取 KV Cache 中的所有历史 KV
        o = flash_attn_with_kvcache(
            q.unsqueeze(1),              # [batch, 1, heads, dim]
            k_cache, v_cache,            # 完整的 KV Cache
            cache_seqlens=context.context_lens,  # 每个序列的长度
            block_table=context.block_tables,    # 通过页表索引 Block
            causal=True,
        )
    return o
```

图解两种注意力：

```
=== Prefill 注意力 ===                    === Decode 注意力 ===

Q: [q₁, q₂, q₃, q₄, q₅]                Q: [q₆]  (只有 1 个)
K: [k₁, k₂, k₃, k₄, k₅]                K: 从 KV Cache 读取
V: [v₁, v₂, v₃, v₄, v₅]                    [k₁, k₂, k₃, k₄, k₅, k₆]

注意力矩阵（因果掩码）:                   注意力向量:
    k₁  k₂  k₃  k₄  k₅                      k₁  k₂  k₃  k₄  k₅  k₆
q₁ [✓   ✗   ✗   ✗   ✗ ]                 q₆ [ ✓   ✓   ✓   ✓   ✓   ✓ ]
q₂ [✓   ✓   ✗   ✗   ✗ ]
q₃ [✓   ✓   ✓   ✗   ✗ ]                 → 一个向量 × 矩阵乘法
q₄ [✓   ✓   ✓   ✓   ✗ ]                    计算量小，但要读所有 KV
q₅ [✓   ✓   ✓   ✓   ✓ ]

→ 大矩阵运算，计算密集
```

---

## 7. LM Head 的优化：只看最后一个 token

在 [embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py) 中，Prefill 阶段 LM Head 有一个重要优化：

```python
# embed_head.py - ParallelLMHead.forward()

def forward(self, x):
    if context.is_prefill:
        # 优化：Prefill 时只计算每个序列最后一个 token 的 logits
        last_indices = context.cu_seqlens_q[1:] - 1
        x = x[last_indices].contiguous()
        # 例如 cu_seqlens_q = [0, 12, 20]
        # last_indices = [11, 19] → 只取第 11 和 19 个 hidden_state

    logits = F.linear(x, self.weight)    # hidden → vocab_size
    ...
```

**为什么？** 因为 Prefill 处理了 N 个 token，但采样只发生在最后一个位置。前面位置的 logits 没有用，不需要做 hidden_size → vocab_size 的大矩阵乘法（vocab_size 通常 10 万+，计算量很大）。

```
Prefill 输出 hidden_states: [h₁, h₂, h₃, ..., h₁₂]
                                                ↑
                                          只需要 h₁₂ 的 logits
                                          从它采样出第一个生成 token

Decode 输出 hidden_states: [h₁₃]
                             ↑
                       只有 1 个，直接计算 logits
```

---

## 8. 后处理：token 追加与终止判断

在 [scheduler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/scheduler.py) 中，Prefill 和 Decode 的后处理逻辑是相同的：

```python
# scheduler.py - postprocess()

def postprocess(self, seqs, token_ids):
    for seq, token_id in zip(seqs, token_ids):
        seq.append_token(token_id)    # 追加新 token

        # 检查是否完成
        if (not seq.ignore_eos and token_id == self.eos) \
           or seq.num_completion_tokens == seq.max_tokens:
            seq.status = FINISHED
            self.block_manager.deallocate(seq)   # 释放 KV Cache
            self.running.remove(seq)
```

一个完整请求的状态转换：

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request()
    WAITING --> RUNNING: schedule() Prefill
    RUNNING --> RUNNING: schedule() Decode (每步)

    RUNNING --> FINISHED: 生成 EOS 或达 max_tokens
    RUNNING --> WAITING: 被抢占 (KV Cache 不足)

    FINISHED --> [*]: 释放 KV Cache, 返回结果
```

---

## 9. Continuous Batching：Prefill 和 Decode 的交织

### 9.1 传统 Static Batching 的问题

```
时间 →
Seq 1: [====Prefill====][==Decode==][完成]
Seq 2: [====Prefill====][======Decode======][完成]
Seq 3: [====Prefill====][=Decode=][完成]
                                           ↑
                                    Seq 1,3 已完成
                                    但 GPU 还在等 Seq 2
                                    资源浪费！
```

### 9.2 Continuous Batching 的解法

nano-vllm 的调度器实现了 Continuous Batching —— 完成的序列立即让位，新请求立即插入：

```
时间 →
Seq 1: [=Prefill=][=Decode=][完成]
Seq 2: [=Prefill=][=====Decode=====][完成]
Seq 3: [=Prefill=][Decode][完成]
                           ↑
Seq 4:              [Prefill][==Decode==][完成]  ← Seq 3 完成后立即处理 Seq 4
Seq 5:                       [Prefill][Decode][完成] ← Seq 1 完成后处理 Seq 5
```

代码中的实现：

```python
# scheduler.py - schedule()

# Prefill 优先：有新请求就先做 Prefill
if self.waiting:           # ← 有等待中的新请求
    # ... 尝试 Prefill 调度 ...
    if scheduled_seqs:
        return seqs, True  # ← 本步做 Prefill

# 没有新请求才做 Decode
# ... Decode 调度 ...
return seqs, False         # ← 本步做 Decode
```

> [!NOTE]
> 在 nano-vllm 中，一步只做 Prefill **或** Decode，不会混合。这是因为 Prefill 使用 `flash_attn_varlen_func`，Decode 使用 `flash_attn_with_kvcache`，两者的输入格式和计算方式完全不同。

---

## 10. CUDA Graph：Decode 阶段的加速利器

### 10.1 为什么 Decode 需要 CUDA Graph？

Decode 每步的计算量很小（只有 1 个 token / 序列），但要启动几百个 CUDA kernel。**CPU 启动 kernel 的开销（~10μs/kernel）甚至超过了 kernel 本身的执行时间**。

```
无 CUDA Graph:                              有 CUDA Graph:
CPU: launch → launch → launch → ...         CPU: replay()  ← 一次提交
GPU: [ker1][ker2][ker3] ...                  GPU: [ker1][ker2][ker3] ...
      ↑gap↑ ↑gap↑                                 无 gap！
      CPU 开销导致的空闲
```

### 10.2 CUDA Graph 的录制

在 [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) 的 `capture_cudagraph()` 中：

```python
# model_runner.py - capture_cudagraph()

def capture_cudagraph(self):
    # 为不同 batch size 预录 CUDA Graph
    # graph_bs = [1, 2, 4, 8, 16, 32, 48, 64, ...]
    self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))

    # 预分配固定缓冲区（CUDA Graph 要求地址不变）
    input_ids = torch.zeros(max_bs, dtype=torch.int64)
    positions = torch.zeros(max_bs, dtype=torch.int64)
    outputs = torch.zeros(max_bs, hidden_size)

    for bs in reversed(self.graph_bs):   # 从大到小录制
        graph = torch.cuda.CUDAGraph()

        # 先 warmup 一次
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

        # 录制！
        with torch.cuda.graph(graph, self.graph_pool):
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

        self.graphs[bs] = graph
```

### 10.3 Decode 执行时使用 CUDA Graph

```python
# model_runner.py - run_model() (Decode 路径)

bs = input_ids.size(0)    # 实际 batch size

# 找到最小的够用的预录 graph（如 bs=5 → 用 graph[8]）
graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]

# 将实际数据拷贝到录制时的缓冲区
graph_vars["input_ids"][:bs] = input_ids
graph_vars["positions"][:bs] = positions
graph_vars["slot_mapping"].fill_(-1)         # 清空 padding
graph_vars["slot_mapping"][:bs] = slot_mapping

graph.replay()    # 一次性执行所有 kernel！

return model.compute_logits(graph_vars["outputs"][:bs])
```

> [!NOTE]
> Prefill 不使用 CUDA Graph 因为 prompt 长度变化大；而 CUDA Graph 录制时的张量形状是固定的。Decode 每步都是少量 token，用几个固定 batch size 的 Graph 就能覆盖所有情况。

---

## 11. 性能指标：Prefill 吞吐 vs Decode 吞吐

在 [llm_engine.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/llm_engine.py) 的 `generate()` 中分别统计两个阶段的吞吐量：

```python
# llm_engine.py - generate()

output, num_tokens = self.step()

if num_tokens > 0:
    # Prefill: num_tokens = 总处理 token 数
    prefill_throughput = num_tokens / elapsed_time      # tokens/s
else:
    # Decode: num_tokens = -batch_size
    decode_throughput = -num_tokens / elapsed_time      # tokens/s

pbar.set_postfix({
    "Prefill": f"{int(prefill_throughput)}tok/s",
    "Decode": f"{int(decode_throughput)}tok/s",
})
```

典型性能数据（参考值）：

| 指标 | Prefill | Decode |
|------|---------|--------|
| 吞吐量 | ~10,000 tok/s | ~100 tok/s（单序列） |
| GPU 利用率 | 80~95% | 5~20% |
| 瓶颈 | 计算（FLOPS） | 内存带宽（GB/s） |
| 每步 token 数 | N（prompt 长度） | 1 |
| CUDA Graph | ❌ 不适用 | ✅ 显著加速 |

---

## 12. 完整对比总结

```mermaid
graph TB
    subgraph "Prefill 阶段"
        direction TB
        P1["📥 输入: 所有 prompt token\n(packed 变长格式)"]
        P2["🧮 计算: 大矩阵乘法\nCompute-bound"]
        P3["📝 KV Cache: 批量写入\nslot_mapping 覆盖整个 prompt"]
        P4["👁️ 注意力: flash_attn_varlen_func\n使用 cu_seqlens 标记序列边界"]
        P5["🎯 LM Head: 只算最后 1 个 token\n节省 vocab_size 维的计算"]
        P6["⚡ 优化: 无 CUDA Graph\nPrefix Cache 跳过已缓存部分"]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end

    subgraph "Decode 阶段"
        direction TB
        D1["📥 输入: 每个序列 1 个 token\n(last_token)"]
        D2["🧮 计算: 小矩阵 × 大权重\nMemory-bound"]
        D3["📝 KV Cache: 追加 1 个 slot\nblock 满时分配新 block"]
        D4["👁️ 注意力: flash_attn_with_kvcache\n通过 block_table 读取历史 KV"]
        D5["🎯 LM Head: 每个序列都算\nbatch_size 个 token"]
        D6["⚡ 优化: CUDA Graph 加速\n减少 kernel launch 开销"]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end
```

| 维度 | Prefill | Decode | 代码位置 |
|------|---------|--------|----------|
| 触发条件 | waiting 队列有新请求 | 没有新请求 | [scheduler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/scheduler.py) `schedule()` |
| 输入准备 | `prepare_prefill()` | `prepare_decode()` | [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) |
| 注意力 API | `flash_attn_varlen_func` | `flash_attn_with_kvcache` | [attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) |
| KV Cache | `allocate()` 分配 Block | `may_append()` 追加 Block | [block_manager.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/block_manager.py) |
| 执行路径 | 直接执行模型 | CUDA Graph replay | [model_runner.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/engine/model_runner.py) `run_model()` |
| LM Head | 只取最后一个 token | 所有 token | [embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py) |
