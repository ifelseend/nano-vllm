# 大语言模型（LLM）基础原理 —— 读懂 nano-vllm 的前置知识

> 本报告从零讲解大语言模型的工作原理，作为阅读 nano-vllm 源码的前置知识。不需要任何深度学习基础，我们从"模型到底在做什么"开始。

---

## 1. 大语言模型在做什么？

### 1.1 一句话概括

**大语言模型（LLM）做的事情本质上就是：给定前面的文字，预测下一个字。**

```
输入: "今天天气"     → 模型预测 → "真" (概率 0.35)
输入: "今天天气真"   → 模型预测 → "好" (概率 0.42)
输入: "今天天气真好" → 模型预测 → "！" (概率 0.51)
```

它不是"理解"语言，而是学会了语言的**统计规律** —— 在海量文本中，"今天天气"后面出现"真"的概率确实很高。

### 1.2 更准确地说

模型的输入和输出是这样的：

```
输入: 一段文字 (如 "请写一首诗")
      ↓
模型内部: 一系列复杂的数学计算
      ↓
输出: 词表中每个词的概率分布
      "春" → 0.08
      "山" → 0.05
      "花" → 0.04
      "的" → 0.03
      ... (共 15 万个词，每个都有概率)

然后从这个分布中"采样"出一个词 → "春"
```

**关键理解**：模型每次只预测**一个** token。要生成一段完整的回答，需要反复预测。

---

## 2. Token 与 Tokenizer —— 文字如何变成数字

### 2.1 为什么不能直接用文字？

计算机只能做数学运算，不认识文字。我们需要把文字转换为数字。

### 2.2 什么是 Token？

Token 是模型处理文本的**最小单位**。它不完全等于"字"或"词"：

```
"我喜欢编程"
子词级别:  "我" "喜欢" "编程"       → 3 个 token（常见组合作为一个 token）

"unhappiness"
子词级别:  "un" "happiness"        → 2 个 token（前缀和词根分开）
```

### 2.3 Tokenizer 的工作

**Tokenizer（分词器）** 维护一个"词表"（Vocabulary），把文字和数字互相转换：

```
词表 (约 15 万个条目):
  编号 0:     "<pad>"    (填充符)
  编号 872:   "好"
  编号 4231:  "你"
  编号 15893: "编程"
  ...

编码 (Encode): "你好" → [4231, 872]
解码 (Decode): [4231, 872] → "你好"
```

在 nano-vllm 中，tokenizer 的使用位于 `llm_engine.py`：

```python
self.tokenizer = AutoTokenizer.from_pretrained(config.model)

# 编码：文字 → token IDs
token_ids = self.tokenizer.encode("你好世界")    # → [4231, 872, ...]

# 解码：token IDs → 文字
text = self.tokenizer.decode([4231, 872])         # → "你好"
```

---

## 3. 向量与嵌入 —— 数字如何获得"含义"

### 3.1 独热编码的问题

最简单的做法：用 15 万维的向量表示每个 token，对应位置填 1，其余填 0。

```
"你" → [0, 0, ..., 1, ..., 0, 0]   (第 4231 位是 1)
"好" → [0, 0, ..., 1, ..., 0, 0]   (第 872 位是 1)
```

**问题**：这种表示无法体现词与词之间的关系。"猫"和"狗"的向量距离与"猫"和"汽车"一样远。

### 3.2 嵌入向量（Embedding）

**嵌入**把每个 token 映射为一个稠密的低维向量（如 3584 维），让语义相近的词在向量空间中靠近：

```
"猫" → [0.82, -0.15, 0.33, ..., 0.47]   ┐
"狗" → [0.79, -0.12, 0.30, ..., 0.51]   ├ 距离近！
"金鱼" → [0.71, -0.08, 0.28, ..., 0.44]  ┘

"汽车" → [-0.45, 0.67, -0.21, ..., 0.12]  ← 距离远
```

嵌入矩阵的形状：**[词表大小, 嵌入维度] = [152064, 3584]**

```
查表操作 (没有"计算"，就是根据编号取出对应行):
  token_id = 4231
  embedding = Embedding_Matrix[4231]   # → 3584 维向量
```

在 nano-vllm 中对应 `layers/embed_head.py`。

---

## 4. Transformer 架构 —— 模型的"骨架"

### 4.1 整体结构

现代 LLM（如 GPT、Qwen、LLaMA）都使用 **Decoder-Only Transformer** 架构：

```mermaid
flowchart TD
    A["输入 Token IDs\n[4231, 872, 1563]"] --> B["Embedding\n查表得到 3 个向量"]
    B --> C["Decoder Layer 1"]
    C --> D["Decoder Layer 2"]
    D --> E["..."]
    E --> F["Decoder Layer 32"]
    F --> G["RMSNorm"]
    G --> H["LM Head\n向量 → 概率分布"]
    H --> I["Sampler\n采样出下一个 token"]
```

核心就是 **N 个 Decoder Layer 堆叠**（Qwen3-7B 有 28 层，14B 有 40 层）。

### 4.2 单个 Decoder Layer 的内部

每个 Decoder Layer 包含两个子模块：

```mermaid
flowchart TD
    subgraph "一个 Decoder Layer"
        I[输入向量] --> N1["RMSNorm\n归一化"]
        N1 --> SA["Self-Attention\n让 token 互相交流"]
        SA --> ADD1["+ 残差连接"]
        I --> ADD1
        ADD1 --> N2["RMSNorm\n归一化"]
        N2 --> FFN["FFN\n提取深层特征"]
        FFN --> ADD2["+ 残差连接"]
        ADD1 --> ADD2
        ADD2 --> O[输出向量]
    end
```

在 nano-vllm 中对应 `models/qwen3.py` 的 `Qwen3DecoderLayer`。

下面我们深入讲解每个组件。

---

## 5. 自注意力（Self-Attention）—— 核心中的核心

### 5.1 注意力解决什么问题？

**问题**：如何让每个 token 获取其他 token 的信息？

```
"小猫坐在垫子上，它很可爱"

处理 "它" 这个 token 时：
  - "它" 需要知道自己指代的是 "小猫"
  - 而不是 "垫子"
  - 注意力机制让 "它" 能够自动学会关注 "小猫"
```

### 5.2 Q、K、V 是什么？

自注意力用三个角色来类比**信息检索**：

| 角色 | 全称 | 类比 | 做什么 |
|------|------|------|-------|
| **Q** | Query（查询） | 搜索关键词 | "我想找什么信息？" |
| **K** | Key（键） | 文档标题 | "我提供什么类型的信息？" |
| **V** | Value（值） | 文档内容 | "我的实际信息内容" |

每个 token 同时扮演三个角色 —— 既可以查询别人（Q），也可以被别人查询（K），还提供信息（V）。

### 5.3 注意力的计算过程

```
步骤 1: 线性投影
  Q = hidden × W_q    (每个 token 生成一个 Query 向量)
  K = hidden × W_k    (每个 token 生成一个 Key 向量)
  V = hidden × W_v    (每个 token 生成一个 Value 向量)

步骤 2: 计算注意力分数
  score = Q × K^T / √d    (Query 和每个 Key 做点积)
  ↓
  "它" 的 Q  ·  "小猫" 的 K = 8.5  (高分 → 相关！)
  "它" 的 Q  ·  "垫子" 的 K = 2.1  (低分 → 不太相关)

步骤 3: 因果掩码 (Causal Mask)
  每个 token 只能看到它前面的 token（不能看未来）
  ┌                      ┐
  │ ✓  ✗  ✗  ✗  ✗  ✗  ✗ │   "小" 只看自己
  │ ✓  ✓  ✗  ✗  ✗  ✗  ✗ │   "猫" 看 "小" 和自己
  │ ✓  ✓  ✓  ✗  ✗  ✗  ✗ │   "坐" 看 "小猫" 和自己
  │ ...                   │
  │ ✓  ✓  ✓  ✓  ✓  ✓  ✓ │   "它" 看所有前面的 token
  └                      ┘

步骤 4: Softmax 归一化
  scores → 概率:  [0.01, 0.72, 0.05, 0.02, 0.15, 0.03, 0.02]
                         ↑ "小猫" 得到最高注意力权重

步骤 5: 加权求和
  output = 0.01×V("小") + 0.72×V("猫") + 0.05×V("坐") + ...
  → "它" 的新向量融合了 "猫" 的信息
```

### 5.4 多头注意力（Multi-Head Attention）

一组 Q/K/V 只能关注一种"关系"。**多头注意力**使用多组 Q/K/V，让模型同时关注多种关系：

```
头 1: 关注语法关系    ("它" → "小猫"，主语指代)
头 2: 关注语义相似性  ("可爱" → "小猫"，描述属性)
头 3: 关注位置关系    ("它" → "上"，空间位置)
...
共 32 个头，每个独立捕捉不同的关系模式
```

在代码中：

```python
# qwen3.py - Qwen3Attention
self.num_heads = 32        # Q 头数
self.num_kv_heads = 8      # KV 头数 (GQA: 4个Q头共享1组KV)
self.head_dim = 128        # 每个头的维度
```

### 5.5 GQA（Grouped Query Attention）

传统多头注意力中 Q/K/V 头数相同（各 32 个）。**GQA** 让多个 Q 头共享一组 K/V 头：

```
传统 MHA:  32 个 Q 头, 32 个 K 头, 32 个 V 头  → KV Cache 大
GQA:      32 个 Q 头,  8 个 K 头,  8 个 V 头   → KV Cache 小 75%

每 4 个 Q 头共享 1 组 KV：
  Q 头 0~3   → 共享 KV 头 0
  Q 头 4~7   → 共享 KV 头 1
  ...
  Q 头 28~31 → 共享 KV 头 7
```

**好处**：KV Cache 大小减少为原来的 1/4，能同时处理更多请求。效果几乎不损失。

---

## 6. 前馈网络（FFN）—— 特征提取器

### 6.1 为什么需要 FFN？

注意力层负责 token 间的**信息交流**，但每个 token 自身的**特征提取**需要 FFN 来完成。

类比：注意力层像"小组讨论"（信息共享），FFN 像"个人思考"（深入分析）。

### 6.2 SwiGLU FFN 的结构

现代 LLM 使用 **SwiGLU**（而非传统的 ReLU FFN）：

```
传统 FFN:
  y = ReLU(x × W₁) × W₂

SwiGLU FFN (Qwen3 使用):
  gate = x × W_gate           ← 门控信号
  up   = x × W_up             ← 直通信号
  y    = SiLU(gate) ⊙ up      ← 门控激活
  out  = y × W_down            ← 降维
```

```mermaid
flowchart LR
    X[输入 x\n3584 维] --> G["W_gate\n3584→14336"]
    X --> U["W_up\n3584→14336"]
    G --> S["SiLU\n激活函数"]
    S --> M["⊙ 逐元素相乘"]
    U --> M
    M --> D["W_down\n14336→3584"]
    D --> Y[输出\n3584 维]
```

**维度变化**：3584 → 14336 → 3584（先升维提取特征，再降维回原尺寸）。

### 6.3 SiLU 激活函数

```
SiLU(x) = x × sigmoid(x)

sigmoid(x) = 1 / (1 + e^(-x))   ← 将值压缩到 0~1 之间

特点：
  x = -5 → SiLU(-5) ≈ -0.03  (几乎为 0，信号被抑制)
  x = 0  → SiLU(0) = 0
  x = 5  → SiLU(5) ≈ 4.97    (几乎不变，信号通过)

比 ReLU 平滑，有微小的负值区域（允许一定的负信号通过）
```

在 nano-vllm 中对应 `layers/activation.py`。

---

## 7. 归一化与残差连接 —— 让深层网络能工作

### 7.1 残差连接（Residual Connection）

**问题**：网络很深时（32 层），信号逐层传播会**衰减或爆炸**。

**解法**：每一层的输出 = 这一层的计算结果 + 原始输入

```
output = layer(input) + input
                        ^^^^^ 直接跳过，不经过任何计算

即使 layer 学废了（输出接近 0），信号也能通过 "+input" 继续传播。
这就是"残差"——学习输入和输出之间的"差异"而非完整输出。
```

```mermaid
flowchart LR
    I[输入] --> L[层计算]
    L --> ADD["+"]
    I --> ADD
    ADD --> O[输出]
```

### 7.2 RMSNorm 归一化

**问题**：即使有残差连接，每层累加后向量的**数值范围**会逐渐变大。

**解法**：每次计算前做**归一化**——把向量的长度拉回到固定范围：

```
RMSNorm(x) = x / √(mean(x²) + ε) × γ

其中：
  mean(x²) = 向量元素的均方值（衡量"长度"）
  ε = 极小值（防止除以 0）
  γ = 可学习的缩放参数（每个维度一个）
```

直觉：无论输入的数值大小如何，输出的"长度"都被归一化，保证后续层能正常工作。

在 nano-vllm 中对应 `layers/layernorm.py`。

---

## 8. 位置编码（Positional Encoding）—— 顺序信息

### 8.1 注意力的一个"缺陷"

注意力分数 Q·K 只取决于向量内容，**不包含位置信息**。这意味着：

```
"我爱你" 和 "你爱我" 在纯注意力看来完全一样！
```

### 8.2 RoPE（旋转位置编码）

RoPE 通过**旋转向量**来编码位置。不同位置的 token 被旋转不同的角度：

```
位置 0 的向量: 旋转 0°
位置 1 的向量: 旋转 θ°
位置 2 的向量: 旋转 2θ°
...
```

旋转后：
- 位置 3 和位置 1 的 Q·K 值取决于它们的**相对距离 2**
- 无论它们出现在序列的哪里，只要距离是 2，注意力分数就相同

在 nano-vllm 中对应 `layers/rotary_embedding.py`。

---

## 9. 从训练到推理 —— 视角的转换

### 9.1 训练：并行的

训练时所有 token 都是已知的（来自训练语料），可以**并行计算所有位置的损失**：

```
输入:  "今天天气真好"
目标:  "天天气真好！"  (每个位置的目标是下一个 token)

所有位置同时计算，一次反向传播更新所有参数。
```

### 9.2 推理：串行的

推理时需要**逐个生成** token（因为下一个 token 依赖上一个的采样结果）：

```
步骤 1: 输入 "请写诗"     → 模型计算 → 采样出 "春"
步骤 2: 输入 "请写诗春"   → 模型计算 → 采样出 "眠"
步骤 3: 输入 "请写诗春眠" → 模型计算 → 采样出 "不"
...
```

### 9.3 推理的两大挑战

| 挑战 | 原因 | 对应的优化 |
|------|------|-----------|
| **重复计算** | 每步都重新计算所有历史 token 的 K/V | **KV Cache**：缓存已计算的 K/V |
| **GPU 利用率低** | Decode 每步只有 1 个 token，矩阵乘法太小 | **Continuous Batching**：多个请求一起 decode |

这正是 nano-vllm 解决的核心问题。

---

## 10. 推理的两个阶段：Prefill 与 Decode

### 10.1 Prefill（预填充）

处理用户输入的 prompt，**一次性计算所有 token 的 KV 并缓存**：

```
用户输入: "请用Python写快排" (12 个 token)

Prefill: 一次性处理 12 个 token
  → 计算 12 组 KV 向量
  → 存入 KV Cache
  → 采样出第 1 个生成 token
```

- **特点**：大矩阵运算，计算密集（compute-bound），GPU 利用率高

### 10.2 Decode（解码）

逐个生成新 token，**每步只输入 1 个 token，但读取所有缓存的 KV**：

```
Decode 步骤 1:
  输入: 上一步生成的 "def" (1 个 token)
  → 计算 1 组新的 KV，追加到 Cache
  → 注意力：用 1 个 Q 去 attend 所有 13 个 KV (12 + 1)
  → 采样出 "quick"
```

- **特点**：小矩阵运算但大量读取，内存带宽密集（memory-bound），GPU 利用率低

---

## 11. 推理优化概览 —— nano-vllm 做了什么

nano-vllm 实现了以下核心优化，让 LLM 推理更快更高效：

```mermaid
mindmap
  root((推理优化))
    KV Cache
      避免重复计算 K/V
      PagedAttention 分块管理
      Prefix Cache 复用前缀
    批处理
      Continuous Batching
      Prefill 优先调度
      抢占机制
    计算优化
      Flash Attention
      CUDA Graph 加速 Decode
      torch.compile 算子融合
    并行化
      张量并行 多GPU
      NCCL 通信
      共享内存指令传递
```

| 优化技术 | 解决的问题 | 对应源码 |
|----------|-----------|---------|
| **KV Cache** | 避免重复计算 | `layers/attention.py` |
| **PagedAttention** | KV Cache 显存碎片/浪费 | `engine/block_manager.py` |
| **Prefix Caching** | 相同前缀的重复计算 | `engine/block_manager.py` |
| **Continuous Batching** | GPU 利用率低 | `engine/scheduler.py` |
| **Flash Attention** | 注意力的 O(N²) 显存 | `layers/attention.py` |
| **CUDA Graph** | Decode 的 kernel launch 开销 | `engine/model_runner.py` |
| **Tensor Parallelism** | 单 GPU 放不下模型 | `layers/linear.py`, `layers/embed_head.py` |
| **torch.compile** | 小算子的 kernel 融合 | `layers/layernorm.py`, `layers/activation.py` |

---

## 12. 完整推理流程图

把所有知识串起来，LLM 推理的完整流程如下：

```mermaid
flowchart TD
    subgraph "用户层"
        U["用户输入: '请写一首诗'"]
    end

    subgraph "Tokenizer"
        T["Encode: '请写一首诗' → [8943, 5182, 372, 9014, 7822]"]
    end

    subgraph "调度器 (Scheduler)"
        S1["加入 waiting 队列"]
        S2{"有等待的请求？"}
        S3["Prefill 调度\n分配 KV Cache Block"]
        S4["Decode 调度\n可能追加 Block"]
    end

    subgraph "模型前向 (每个 Decoder Layer × N)"
        E["Embedding: token_id → 向量"]
        N1["RMSNorm"]
        QKV["QKV 投影 (线性层)"]
        ROPE["RoPE 位置编码"]
        ATT["Attention\n写 KV Cache + 计算注意力"]
        N2["RMSNorm"]
        FFN_["FFN: gate_up → SiLU × gate → down"]
    end

    subgraph "采样"
        LM["LM Head: 向量 → 15 万维 logits"]
        SAM["Sampler: logits ÷ temp → softmax → Gumbel-Max"]
        TOK["输出: token_id = 6281 ('春')"]
    end

    subgraph "后处理"
        PP["追加 token 到序列"]
        CHK{"EOS 或达到 max_tokens?"}
        DEC["Decode: token_ids → '春眠不觉晓'"]
    end

    U --> T --> S1 --> S2
    S2 -->|是| S3 --> E
    S2 -->|否| S4 --> E
    E --> N1 --> QKV --> ROPE --> ATT --> N2 --> FFN_
    FFN_ --> LM --> SAM --> TOK --> PP --> CHK
    CHK -->|否| S2
    CHK -->|是| DEC
```

---

## 13. 关键术语速查表

| 术语 | 英文 | 含义 |
|------|------|------|
| Token | Token | 模型处理的文本最小单位 |
| 词表 | Vocabulary | token 与编号的对应关系，约 15 万条 |
| 嵌入 | Embedding | token 编号 → 稠密向量 |
| 隐藏状态 | Hidden State | token 在模型内部的向量表示 |
| 注意力 | Attention | 让 token 互相交流信息的机制 |
| Q/K/V | Query/Key/Value | 注意力的三个角色：查询/键/值 |
| 多头注意力 | Multi-Head Attention | 多组独立的 Q/K/V，捕捉不同关系 |
| GQA | Grouped Query Attention | 多个 Q 头共享一组 KV 头 |
| FFN | Feed-Forward Network | 前馈网络，提取特征的非线性变换 |
| RMSNorm | Root Mean Square Norm | 归一化层，稳定数值范围 |
| 残差连接 | Residual Connection | 跳跃连接，避免梯度消失 |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| KV Cache | KV Cache | 缓存已计算的 K/V 向量 |
| Prefill | Prefill | 预填充阶段，处理 prompt |
| Decode | Decode | 解码阶段，逐个生成 token |
| Logits | Logits | 模型输出的原始分数（未归一化） |
| 采样 | Sampling | 从概率分布中选出 token |
| 温度 | Temperature | 控制采样随机性的参数 |
| EOS | End of Sequence | 序列结束标记 |
| 张量并行 | Tensor Parallelism | 将权重矩阵切分到多块 GPU |
