# Layers 目录深度解析 —— 从 Transformer 原理到推理优化

> 本报告从"一个 token 是如何经过模型变成下一个 token 的"出发，逐层讲解 `layers/` 目录中每个文件存在的原因、对应的数学原理，以及 nano-vllm 为推理场景做的优化。

---

## 1. 先看全局：一个 Token 经历了什么？

当你向 LLM 输入一个 token（如 "你"），它在模型内部的旅程如下：

```mermaid
flowchart TD
    A["输入: token_id = 4231\n(文字 '你' 对应的编号)"]

    A --> B["① Embedding\n把数字编号变成向量\n4231 → [0.12, -0.34, ..., 0.56]\nembed_head.py"]

    B --> C["② RMSNorm\n归一化向量长度\nlayernorm.py"]

    C --> D["③ Self-Attention\n'这个 token 应该关注谁？'\nattention.py + rotary_embedding.py"]

    D --> E["④ RMSNorm\n再次归一化\nlayernorm.py"]

    E --> F["⑤ FFN (Feed-Forward Network)\n非线性变换，提取特征\nlinear.py + activation.py"]

    F --> G{{"重复 ②~⑤\n共 N 层 (如 32 层)"}}

    G --> H["⑥ 最终 RMSNorm\nlayernorm.py"]

    H --> I["⑦ LM Head\n向量 → 词表概率分布\nembed_head.py"]

    I --> J["⑧ Sampler\n从概率分布中抽样\nsampler.py"]

    J --> K["输出: token_id = 872\n(文字 '好')"]

    style B fill:#4dabf7,color:#fff
    style C fill:#fab005
    style D fill:#ff6b6b,color:#fff
    style E fill:#fab005
    style F fill:#51cf66,color:#fff
    style H fill:#fab005
    style I fill:#be4bdb,color:#fff
    style J fill:#20c997,color:#fff
```

**`layers/` 目录中的 7 个文件正好对应这条流水线上的 7 个环节**：

| 文件 | 对应环节 | 做什么 |
|------|---------|-------|
| `embed_head.py` | ① Embedding + ⑦ LM Head | 数字 ↔ 向量 的转换 |
| `layernorm.py` | ② ④ ⑥ RMSNorm | 归一化（稳定训练/推理） |
| `attention.py` | ③ 注意力计算 | 决定 token 间的关联 |
| `rotary_embedding.py` | ③ 位置编码 | 告诉模型 token 的顺序 |
| `linear.py` | ③⑤ 线性变换 | 矩阵乘法（神经网络的骨架） |
| `activation.py` | ⑤ 激活函数 | 引入非线性（让网络更有表达力） |
| `sampler.py` | ⑧ 采样 | 从概率中抽出下一个 token |

下面我们逐个讲解。

---

## 2. Embedding —— 把文字变成向量

### 2.1 为什么需要？

计算机不认识文字，只认识数字。Embedding 就是一个**字典查表**操作：

```
词表 (Vocabulary):
  "你" → 4231
  "好" → 872
  "世" → 1563
  ...共 ~15 万个条目

Embedding 矩阵 (形状: [152064, 3584]):
  第 4231 行: [0.12, -0.34, 0.78, ..., 0.56]  ← "你" 的向量表示
  第 872 行:  [0.45, 0.23, -0.11, ..., 0.89]  ← "好" 的向量表示
```

每个 token 被映射为一个 **3584 维的稠密向量**，这个向量蕴含了该 token 的语义信息。

### 2.2 代码实现

在 [embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py) 中：

```python
class VocabParallelEmbedding(nn.Module):
    def forward(self, x):
        y = F.embedding(x, self.weight)    # 查表：token_id → 向量
        return y
```

### 2.3 为什么要"并行"？

Embedding 矩阵非常大（152064 × 3584 ≈ **2 GB**）。在多 GPU 场景下，将词表切分到各个 GPU：

```
GPU 0: 负责 token [0, 76032)      ← 词表前一半
GPU 1: 负责 token [76032, 152064)  ← 词表后一半

查询 token 4231:
  GPU 0: self.weight[4231] → [0.12, ...] ✅ (在范围内)
  GPU 1: 返回零向量 → [0, 0, ...]
  AllReduce(求和) → [0.12, ...]           ← 得到正确结果
```

---

## 3. Linear —— 神经网络的骨架

### 3.1 为什么需要？

**线性层（矩阵乘法）是神经网络最基本的运算**。Transformer 中几乎所有"变换"都是线性层：

```
Q = hidden × W_q     ← Q 投影（线性层）
K = hidden × W_k     ← K 投影（线性层）
V = hidden × W_v     ← V 投影（线性层）
O = attn_out × W_o   ← O 投影（线性层）
gate = hidden × W_gate   ← FFN gate（线性层）
up   = hidden × W_up     ← FFN up（线性层）
down = intermediate × W_down  ← FFN down（线性层）
```

**一个 Decoder Layer 中有 7 个线性层**，它们占了模型参数量的绝大部分。

### 3.2 张量并行：把大矩阵切分到多 GPU

单块 GPU 可能放不下所有权重，需要**张量并行（Tensor Parallelism）**。[linear.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/linear.py) 实现了两种切分方式：

```
Column Parallel（列并行）：按输出维度切
用于 QKV 投影和 Gate/Up 投影

  完整矩阵 W [3584, 3584]
  ┌──────────┬──────────┐
  │ GPU 0    │ GPU 1    │
  │ 前 1792列 │ 后 1792列 │
  └──────────┴──────────┘
  y = x @ W
  → GPU 0 得到输出前半   无需通信！
  → GPU 1 得到输出后半

Row Parallel（行并行）：按输入维度切 + AllReduce
用于 O 投影和 Down 投影

  完整矩阵 W [3584, 3584]
  ┌──────────┐
  │ GPU 0    │ 前 1792 行
  ├──────────┤
  │ GPU 1    │ 后 1792 行
  └──────────┘
  y = x₀ @ W₀ + x₁ @ W₁    ← 需要 AllReduce 求和
```

Megatron-LM 经典模式 —— Column → Row 配对，一个完整子模块只需要 **1 次 AllReduce**：

```mermaid
graph LR
    A[输入 x] --> B["Column Parallel\n(QKV / Gate+Up)\n无通信"]
    B --> C["中间计算\n(注意力 / 激活)"]
    C --> D["Row Parallel\n(O / Down)\nAllReduce ✅"]
    D --> E[输出 y]
```

### 3.3 合并投影 —— 减少 kernel 调用

nano-vllm 还做了两个重要合并：

```python
# Q/K/V 合并为 1 个矩阵 → 1 次矩阵乘法代替 3 次
class QKVParallelLinear:
    # output = [Q, K, V] = hidden @ W_qkv
    # 而非分别计算 Q = hidden @ W_q, K = hidden @ W_k, V = hidden @ W_v

# gate/up 合并为 1 个矩阵 → 1 次矩阵乘法代替 2 次
class MergedColumnParallelLinear:
    # output = [gate, up] = hidden @ W_gate_up
```

**原因**：GPU 上矩阵乘法的效率与矩阵大小正相关。一个大矩阵乘法比多个小矩阵乘法更快（更好地利用 GPU 并行度）。

---

## 4. Attention —— 模型的"眼睛"

### 4.1 为什么需要注意力？

Transformer 的核心问题：**如何让每个 token 获取其他 token 的信息？**

```
句子："小猫坐在垫子上，它很可爱"

"它" 指的是什么？模型需要一种机制来让 "它" 关注到 "小猫"。
这就是自注意力 (Self-Attention)：

  Q("它") · K("小猫") = 高分 → "它" 会关注 "小猫"
  Q("它") · K("垫子") = 低分 → "它" 不太关注 "垫子"
```

### 4.2 Attention 的计算公式

```
Attention(Q, K, V) = softmax(Q × K^T / √d) × V
```

图解：

```
Q ("它" 的查询向量) × K^T (所有 token 的索引向量)
= [0.1, 0.8, 0.3, 0.05, ...]   ← 注意力分数

softmax → [0.05, 0.7, 0.15, 0.02, ...]   ← 归一化为概率

× V (所有 token 的内容向量)
= 加权求和 → "它" 的新向量表示（融合了 "小猫" 的信息）
```

### 4.3 推理中的特殊处理

[attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) 做了三件推理特有的事：

**① 写入 KV Cache（Triton Kernel）**

```python
# 用 Triton GPU 内核将新的 K/V 写入 PagedAttention 的缓存
store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
```

每个 token 的 K/V 向量需要写入 KV Cache 的指定位置（由 slot_mapping 决定）。使用 Triton 编写 GPU 内核实现高效的**散列写入**。

**② Prefill 用 flash_attn_varlen_func**

```python
# Prefill：多个变长序列打包在一起，用 cu_seqlens 标记边界
o = flash_attn_varlen_func(q, k, v,
    cu_seqlens_q=..., cu_seqlens_k=..., causal=True)
```

**③ Decode 用 flash_attn_with_kvcache**

```python
# Decode：Q 只有 1 个 token，K/V 从 PagedAttention Cache 读取
o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
    cache_seqlens=..., block_table=..., causal=True)
```

> [!NOTE]
> 如果不用 Flash Attention，标准注意力需要构建 N×N 的注意力矩阵，显存 O(N²)。Flash Attention 通过分块计算降到 O(N)，并且速度更快（减少 HBM 读写）。这对长序列推理至关重要。

---

## 5. Rotary Embedding (RoPE) —— 告诉模型"顺序"

### 5.1 为什么需要位置编码？

**注意力机制是"位序无关"的**——如果你把输入 token 的顺序打乱，注意力分数不会变（因为 Q·K 只看向量内容，不看位置）。

```
"我爱你" → Q("我") · K("爱") = 某个分数
"爱我你" → Q("我") · K("爱") = 同一个分数 ← 问题！语义完全不同
```

所以需要位置编码把**位置信息注入到向量中**。

### 5.2 RoPE 如何工作？

[rotary_embedding.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/rotary_embedding.py) 实现的 RoPE 不是把位置"加到"向量上，而是**旋转**向量：

```
核心思想：把向量的每两个维度看作一个二维坐标，做旋转变换

  [x₁, x₂] → [x₁·cos(θ) - x₂·sin(θ), x₂·cos(θ) + x₁·sin(θ)]

旋转角度 θ = 位置 × 频率：
  位置 0 → 旋转 0°
  位置 1 → 旋转 θ°
  位置 2 → 旋转 2θ°
  ...
```

代码中的实现：

```python
# rotary_embedding.py

def apply_rotary_emb(x, cos, sin):
    x1, x2 = torch.chunk(x, 2, dim=-1)    # 向量分成两半
    y1 = x1 * cos - x2 * sin               # 旋转公式
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1)
```

**RoPE 的优势**：旋转后两个 token 的 Q·K 只取决于**相对距离**（而非绝对位置），且可推广到任意长度。

```
Q(位置3) · K(位置1) 的值只取决于 3-1=2（相对距离）
无论这两个 token 出现在序列的 [1,3] 还是 [101,103]，注意力分数相同
```

---

## 6. RMSNorm —— 稳定训练和推理

### 6.1 为什么需要归一化？

深度网络中，数据经过多层变换后**数值范围可能越来越大或越来越小**（数值不稳定），导致梯度爆炸/消失。归一化层将每一层的输出"拉回"到合理范围。

```
没有归一化:                      有归一化:
层 1: [0.5, -0.3, 0.8]          [0.5, -0.3, 0.8]
层 2: [5.2, -3.1, 8.4]          [0.6, -0.4, 0.9]    ← 拉回
层 3: [52, -31, 84]  💥          [0.5, -0.3, 0.8]    ← 稳定
```

### 6.2 RMSNorm vs LayerNorm

[layernorm.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/layernorm.py) 实现的是 **RMSNorm**（Root Mean Square Norm），比传统 LayerNorm 更简单更快：

```
LayerNorm: y = (x - mean(x)) / √(var(x) + ε) × γ + β
RMSNorm:   y = x / √(mean(x²) + ε) × γ

区别: RMSNorm 不减均值、不加偏置 → 计算量更少，效果相当
```

### 6.3 融合优化：Add + RMSNorm

Transformer 每层都有 **残差连接 + 归一化**：

```python
# 朴素实现（两次显存读写）：
hidden = hidden + residual        # 读写一次
hidden = RMSNorm(hidden)          # 再读写一次

# 融合实现（一次显存读写）：
hidden, residual = add_rms_forward(hidden, residual)   # 合二为一
```

代码中的实现：

```python
# layernorm.py

@torch.compile    # torch.compile 自动融合算子
def add_rms_forward(self, x, residual):
    x = x.float().add_(residual.float())           # 加法
    residual = x.to(orig_dtype)                      # 保存新残差
    var = x.pow(2).mean(dim=-1, keepdim=True)        # RMS
    x.mul_(torch.rsqrt(var + self.eps))              # 归一化
    return x.to(orig_dtype).mul_(self.weight), residual
```

> [!TIP]
> 对于 Decode 阶段（memory-bound），减少一半的显存读写是非常显著的优化。

---

## 7. Activation (SiLU + Gate) —— 引入非线性

### 7.1 为什么需要激活函数？

**没有激活函数，多层线性层等价于一层线性层**：

```
y = W₂ × (W₁ × x) = (W₂ × W₁) × x = W × x
```

无论堆多少层，表达能力都不会增加。激活函数引入**非线性**，让网络能拟合任意复杂的函数。

### 7.2 SwiGLU：现代 LLM 的选择

[activation.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/activation.py) 实现的是 **SwiGLU**（SiLU + Gate），比传统 ReLU 效果更好：

```
传统 FFN:  output = ReLU(x @ W₁) @ W₂

SwiGLU FFN: output = (SiLU(x @ W_gate) ⊙ (x @ W_up)) @ W_down
             ^^^^    ^^^^^^^^^^^^^^^^   ^^^^^^^^^^
             门控     激活函数            直通路径
             
SiLU(x) = x × sigmoid(x)   ← 平滑的激活函数
⊙ = 逐元素相乘              ← 门控机制（gate 决定让多少信号通过）
```

代码：

```python
# activation.py

@torch.compile
def forward(self, x):
    x, y = x.chunk(2, -1)     # 拆成 gate 和 up 两部分
    return F.silu(x) * y       # SiLU(gate) × up
```

**门控的直觉**：gate 像一个"开关"，学习哪些特征通道应该被激活，哪些应该被抑制。

---

## 8. Sampler —— 从概率到 Token

### 8.1 为什么需要采样？

模型输出的是一个 **15 万维的概率分布**（词表中每个 token 的概率），需要从中选出一个 token：

```
logits (模型原始输出):
  "好":  5.2
  "的":  4.8
  "啊":  3.1
  "是":  2.9
  ...其他 15 万个 token

softmax → 概率:
  "好":  0.35
  "的":  0.25
  "啊":  0.05
  ...

采样 → 选中 "好" (概率最高，但不一定总是选它)
```

### 8.2 温度控制

[sampler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/sampler.py) 中，`temperature` 参数控制采样的随机性：

```
temperature = 0.1 (低温): 分布极度集中 → 几乎总选概率最高的 → 输出确定性强
temperature = 1.0 (标准): 正常分布 → 按概率采样
temperature = 2.0 (高温): 分布变平坦 → 低概率 token 也有机会 → 输出更多样

logits / temperature → softmax → 采样
```

### 8.3 Gumbel-Max 高效采样

代码没有使用传统的 `torch.multinomial`（需要计算 CDF，较慢），而是利用 **Gumbel-Max 技巧**：

```python
# sampler.py

@torch.compile
def forward(self, logits, temperatures):
    logits = logits.float().div_(temperatures.unsqueeze(1))   # 温度缩放
    probs = torch.softmax(logits, dim=-1)                      # 概率分布

    # Gumbel-Max 技巧: argmax(probs / Exp(1)) ≡ multinomial(probs)
    sample = probs.div_(
        torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
    ).argmax(dim=-1)
    return sample
```

**原理**：加入指数分布的随机噪声后取 argmax，数学上等价于按概率值多项式采样，但 argmax 在 GPU 上远快于 multinomial。

---

## 9. LM Head —— 向量变回文字

### 9.1 为什么需要？

模型内部处理的是 3584 维的向量，最终需要转回一个 token。LM Head 做的事情是 Embedding 的**逆操作**：

```
Embedding:  token_id → 向量 (查表)
LM Head:    向量 → logits (矩阵乘法)

数学上: logits = hidden_state × Embedding_Weight^T
```

### 9.2 Prefill 优化：只算最后一个

[embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py) 中的关键优化：

```python
class ParallelLMHead:
    def forward(self, x):
        if context.is_prefill:
            # Prefill 处理了 N 个 token，但只需最后一个的 logits
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices]    # 只取最后一个
        logits = F.linear(x, self.weight)   # [batch, 3584] × [3584, 152064]
```

**为什么**：Prefill 输入了 N 个 token，但采样只需要最后一个位置的输出。如果对所有 N 个 token 都算 logits，要做 N 次 `3584 × 152064` 的矩阵乘法，浪费巨大。

### 9.3 TP 时的 Gather 汇总

多 GPU 时每块 GPU 只能算一部分词表的 logits，需要用 `gather` 拼接：

```python
# GPU 0: logits 覆盖 token [0, 76032)
# GPU 1: logits 覆盖 token [76032, 152064)

dist.gather(logits, all_logits, dst=0)     # 汇集到 rank 0
logits = torch.cat(all_logits, dim=-1)     # 拼接成完整 [0, 152064)
```

> [!NOTE]
> Embedding 用 AllReduce（求和），因为只有一个 GPU 返回非零向量。LM Head 用 Gather（拼接），因为每个 GPU 计算的是不同 token 的 logits。

---

## 10. 总结：每个文件的存在理由

```mermaid
flowchart LR
    subgraph "前处理"
        E["embed_head.py\ntoken → 向量"]
    end

    subgraph "Decoder Layer × N"
        N1["layernorm.py\n归一化"]
        A["attention.py\n注意力\n+ KV Cache"]
        R["rotary_embedding.py\n位置编码"]
        N2["layernorm.py\n归一化"]
        L["linear.py\n矩阵乘法\n(7个/层)"]
        Act["activation.py\nSwiGLU 激活"]
    end

    subgraph "后处理"
        H["embed_head.py\n向量 → logits"]
        S["sampler.py\nlogits → token"]
    end

    E --> N1 --> A
    R -.-> A
    L -.-> A
    A --> N2 --> L --> Act --> L
    L --> H --> S
```

| 文件 | 数学操作 | 不用它会怎样 | 推理特有优化 |
|------|---------|------------|------------|
| [embed_head.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/embed_head.py) | 查表 / 矩阵乘 | 无法将 token 转为向量 | 词表并行、Prefill 只算最后 token |
| [linear.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/linear.py) | Y = XW + b | 没有参数，模型无法学习 | 列/行并行、QKV 合并、Gate+Up 合并 |
| [attention.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/attention.py) | softmax(QK^T/√d)V | token 间无法交互信息 | KV Cache 写入、Triton kernel、Flash Attention |
| [rotary_embedding.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/rotary_embedding.py) | 旋转变换 | 模型不知道 token 顺序 | 预计算 cos/sin、@torch.compile |
| [layernorm.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/layernorm.py) | x / √mean(x²) | 数值不稳定，推理乱码 | Add+Norm 融合、@torch.compile |
| [activation.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/activation.py) | SiLU(x) × y | 多层等价于一层，无表达力 | @torch.compile 融合 |
| [sampler.py](file:///Users/pengcheng.wpc/ai-infra/nano-vllm/nanovllm/layers/sampler.py) | Gumbel-Max 采样 | 无法从分布中选出 token | Gumbel-Max 技巧、@torch.compile |
