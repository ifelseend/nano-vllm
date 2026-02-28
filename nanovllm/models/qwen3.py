"""
Qwen3 模型实现 —— 基于 Transformer 的因果语言模型（Causal LM）。

== 架构概览 ==

Qwen3 是一个标准的 Decoder-Only Transformer 架构：
    输入 → Embedding → N × DecoderLayer → RMSNorm → LM Head → 输出 logits

每个 DecoderLayer 包含：
    Pre-Norm → 自注意力（Self-Attention） → Post-Norm → FFN

其中：
- Pre-Norm / Post-Norm：RMSNorm（均方根归一化）
- Self-Attention：多头注意力 + GQA + RoPE + QKV Norm
- FFN：SwiGLU（Gate + Up → SiLU + multiply → Down）

== 关键特性 ==

1. **GQA（Grouped Query Attention）**：
   Q 头数 > KV 头数（如 num_heads=32, num_kv_heads=8）。
   多个 Q 头共享一组 KV 头，减少 KV Cache 大小。

2. **QKV Norm**：
   Qwen3 在 Q 和 K 投影之后、旋转编码之前，分别对 Q 和 K 做 RMSNorm。
   这是 Qwen3 的特色（在没有 QKV bias 时启用）。

3. **SwiGLU FFN**：
   FFN 使用 SiLU(gate) × up 的门控机制（而非传统的 ReLU），
   gate 和 up 合并为一个投影矩阵 gate_up_proj。

4. **权重绑定（Weight Tying）**：
   Embedding 层和 LM Head 共享同一个权重矩阵。

== 残差连接 ==

Transformer 使用残差连接（skip connection）避免梯度消失：
    output = layer(input) + input

在本实现中，残差连接与 RMSNorm 融合处理：
- 第一层：input_layernorm(x) 做普通 norm，同时保存 residual = x
- 后续层：input_layernorm(x, residual) 做融合的 add + norm

这种链式残差传播避免了每层都做一次显式的加法，减少内存访问。

== packed_modules_mapping ==

定义了 HuggingFace 权重名到 nano-vllm 内部名的映射关系：
- q_proj / k_proj / v_proj → qkv_proj（按 Q/K/V 分片加载）
- gate_proj / up_proj → gate_up_proj（按 gate/up 分片加载）
"""

import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


class Qwen3Attention(nn.Module):
    """
    Qwen3 的多头注意力模块。

    数据流：
        hidden_states → QKV 投影 → [Q, K, V] → QKV Norm → RoPE → Attention → O 投影

    张量并行策略：
    - QKV 投影（Column Parallel）：按注意力头切分，每个 GPU 持有部分 Q/K/V 头
    - O 投影（Row Parallel）：按输入维度切分，计算后 AllReduce
    """

    def __init__(
        self,
        hidden_size: int,            # 隐藏层维度（如 4096）
        num_heads: int,              # Q 的总注意力头数（如 32）
        num_kv_heads: int,           # KV 的总注意力头数（如 8，GQA）
        max_position: int = 4096 * 32,  # 最大位置编码长度
        head_dim: int | None = None,    # 每个头的维度（如 128）
        rms_norm_eps: float = 1e-06,    # RMSNorm 的 epsilon
        qkv_bias: bool = False,         # 是否使用 QKV 偏置（Qwen3 通常为 False）
        rope_theta: float = 10000,      # RoPE 的频率基数
        rope_scaling: tuple | None = None,  # RoPE 缩放配置（如 YaRN）
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()    # 张量并行的 GPU 数

        # ====== 计算每个 GPU 上的 Q / KV 头数 ======
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size        # 每个 GPU 的 Q 头数

        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 每个 GPU 的 KV 头数

        self.head_dim = head_dim or hidden_size // self.total_num_heads  # 每个头的维度
        self.q_size = self.num_heads * self.head_dim      # Q 投影的输出维度（当前 GPU）
        self.kv_size = self.num_kv_heads * self.head_dim  # KV 投影的输出维度（当前 GPU）
        self.scaling = self.head_dim ** -0.5              # 注意力缩放因子 = 1/√d_k
        self.qkv_bias = qkv_bias

        # ====== QKV 投影层 ======
        # 将 Q/K/V 三个投影合并为一个矩阵（QKVParallelLinear），
        # 输出维度 = q_size + k_size + v_size
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        # 为 qkv_proj 声明合并模块映射（用于权重加载）
        self.qkv_proj.packed_modules = ["q_proj", "k_proj", "v_proj"]

        # ====== O 投影层（行并行）======
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )

        # ====== 旋转位置编码（RoPE）======
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )

        # ====== 注意力计算模块 ======
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

        # ====== QKV Norm（Qwen3 特色） ======
        # 当不使用 QKV bias 时（Qwen3 默认），对 Q 和 K 分别做 RMSNorm
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,       # [N] 每个 token 的位置
        hidden_states: torch.Tensor,    # [N, hidden_size] 输入隐藏状态
    ) -> torch.Tensor:
        """
        注意力模块的前向传播。

        数据流：
        1. QKV 投影：hidden_states → qkv_proj → [q, k, v]
        2. reshape：展开为多头格式 [N, num_heads, head_dim]
        3. QKV Norm（可选）：对 Q 和 K 分别做 RMSNorm
        4. RoPE：对 Q 和 K 施加旋转位置编码
        5. Attention：计算注意力输出
        6. O 投影：将注意力输出映射回 hidden_size
        """
        # 1. QKV 投影
        qkv = self.qkv_proj(hidden_states)    # [N, q_size + kv_size + kv_size]

        # 2. 拆分 Q、K、V 并 reshape 为多头格式
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)       # [N, num_heads, head_dim]
        k = k.view(-1, self.num_kv_heads, self.head_dim)    # [N, num_kv_heads, head_dim]
        v = v.view(-1, self.num_kv_heads, self.head_dim)    # [N, num_kv_heads, head_dim]

        # 3. QKV Norm（Qwen3 特色：不使用 bias 时才有）
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # 4. 旋转位置编码
        q, k = self.rotary_emb(positions, q, k)

        # 5. 注意力计算
        o = self.attn(q, k, v)

        # 6. O 投影（将多头注意力输出展平后投影回 hidden_size）
        output = self.o_proj(o.flatten(1, -1))    # flatten: [N, num_heads, head_dim] → [N, num_heads*head_dim]
        return output


class Qwen3MLP(nn.Module):
    """
    Qwen3 的前馈网络（FFN）模块 —— 使用 SwiGLU 激活。

    SwiGLU FFN 的结构：
        hidden → gate_up_proj → [gate, up] → SiLU(gate) × up → down_proj → output

    其中 gate_up_proj 是一个合并的列并行矩阵，down_proj 是行并行矩阵。
    这样一个完整的 FFN 只需要一次 AllReduce（在 down_proj 中）。
    """

    def __init__(
        self,
        hidden_size: int,         # 隐藏层维度（如 4096）
        intermediate_size: int,   # 中间层维度（如 14336，通常是 hidden_size 的 3~4 倍）
        hidden_act: str,          # 激活函数名称（必须是 "silu"）
    ) -> None:
        super().__init__()
        # Gate 和 Up 合并为一个矩阵：输出维度 = 2 × intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,    # gate 和 up 输出大小相同
            bias=False,
        )
        # 为 gate_up_proj 声明合并模块映射
        self.gate_up_proj.packed_modules = ["gate_proj", "up_proj"]

        # Down 投影：intermediate_size → hidden_size
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()    # SiLU + 门控乘法

    def forward(self, x):
        """
        FFN 前向传播：x → gate_up → SiLU(gate) × up → down → output
        """
        gate_up = self.gate_up_proj(x)    # [N, 2 * intermediate_size]
        x = self.act_fn(gate_up)          # [N, intermediate_size]
        x = self.down_proj(x)             # [N, hidden_size]（包含 AllReduce）
        return x


class Qwen3DecoderLayer(nn.Module):
    """
    Qwen3 的 Decoder 层 —— 一层完整的 Transformer 块。

    结构：
        residual ─────────────────── + ─────────────────── + ───→ 输出给下一层
                   ↓                 ↑                      ↑
              input_layernorm  → self_attn   post_attn_norm → mlp

    本实现使用了"链式残差"优化：
    - 残差不是每层都做 hidden = hidden + residual
    - 而是在 RMSNorm 中融合做 (normed, new_residual) = add_rms_forward(x, residual)
    - 减少了一半的显存读写操作
    """

    def __init__(
        self,
        config: Qwen3Config,    # HuggingFace 模型配置
    ) -> None:
        super().__init__()
        # 自注意力模块
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        # FFN 模块
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        # 注意力前的 RMSNorm（Pre-Norm）
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 注意力后、FFN 前的 RMSNorm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decoder 层前向传播。

        链式残差传播：
        - 第 1 层（residual=None）：做普通 RMSNorm，residual = 输入本身
        - 第 2~N 层（residual 非 None）：做融合的 add + RMSNorm

        返回 (hidden_states, residual)，传递给下一层。
        """
        if residual is None:
            # 第一层：普通 norm，保存原始输入作为残差
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            # 后续层：融合 add + norm
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # 自注意力
        hidden_states = self.self_attn(positions, hidden_states)

        # Post-Attention Norm（同样融合 add + norm）
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        # FFN
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


class Qwen3Model(nn.Module):
    """
    Qwen3 主体模型 —— 包含 Embedding + N 层 Decoder + 最终 RMSNorm。
    """

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        # 词嵌入层（词表并行）
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        # N 层 Decoder
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        # 最终 RMSNorm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,      # [N] token ID
        positions: torch.Tensor,       # [N] 位置索引
    ) -> torch.Tensor:
        """
        Qwen3 模型前向传播。

        数据流：
            input_ids → Embedding → [DecoderLayer × N] → RMSNorm → hidden_states
        """
        # 1. Embedding：token IDs → 稠密向量
        hidden_states = self.embed_tokens(input_ids)   # [N, hidden_size]

        # 2. 通过所有 Decoder 层（链式残差传播）
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)

        # 3. 最终的 RMSNorm + 残差加法
        hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states    # [N, hidden_size]


class Qwen3ForCausalLM(nn.Module):
    """
    Qwen3 因果语言模型 —— 顶层封装，包含 Qwen3Model + LM Head。

    packed_modules_mapping：定义权重名称映射，
    用于将 HuggingFace 的独立 q/k/v/gate/up 权重加载到
    合并后的 qkv_proj / gate_up_proj 中。
    """

    # 权重名称映射：HuggingFace 名 → (内部名, shard_id)
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),      # q_proj → qkv_proj 的 Q 分片
        "k_proj": ("qkv_proj", "k"),      # k_proj → qkv_proj 的 K 分片
        "v_proj": ("qkv_proj", "v"),      # v_proj → qkv_proj 的 V 分片
        "gate_proj": ("gate_up_proj", 0), # gate_proj → gate_up_proj 的第 0 个
        "up_proj": ("gate_up_proj", 1),   # up_proj → gate_up_proj 的第 1 个
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)   # Transformer 主体
        # LM Head：将 hidden_states 映射为 vocab_size 维的 logits
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

        # 权重绑定：LM Head 与 Embedding 共享权重矩阵
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """前向传播：返回最后一层的 hidden_states（还没有计算 logits）。"""
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算 logits（单独拆分出来是为了 CUDA Graph 优化）。

        CUDA Graph 录制的是 forward()，不包含 logits 计算，
        因为 logits 计算涉及 gather 通信（不适合录制）。
        """
        return self.lm_head(hidden_states)
