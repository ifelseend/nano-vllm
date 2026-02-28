"""
词嵌入层和语言模型头 —— 处理 token ID 与向量表示的转换。

== VocabParallelEmbedding（词表并行嵌入层）==

Embedding 层将 token ID 映射为稠密向量。
词表通常很大（如 Qwen3 约 15 万），对应的嵌入矩阵也很大。
词表并行将嵌入矩阵按词表维度切分到多块 GPU：

    GPU 0: 负责 token [0, vocab/2)
    GPU 1: 负责 token [vocab/2, vocab)

每块 GPU 只存储自己负责的那部分嵌入行。查表时：
1. 只有负责该 token 的 GPU 返回非零结果
2. 其他 GPU 返回零向量
3. AllReduce 汇总得到最终结果

== ParallelLMHead（并行语言模型头）==

LM Head 将隐藏状态映射回词表大小的 logits，是 Embedding 的"逆操作"：
    logits = hidden_states @ embedding_weight.T

通常 LM Head 与 Embedding 共享权重（权重共享/weight tying）。

LM Head 的并行方式：每块 GPU 用自己持有的 embedding 片段计算部分 logits，
然后用 gather 将所有 GPU 的部分 logits 汇总（拼接而非求和）。

注意 LM Head 中的一个重要优化：
在 prefill 阶段，只有每个序列的**最后一个 token** 需要计算 logits
（因为采样只发生在最后一个位置），所以先用 cu_seqlens_q 提取最后的位置。
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):
    """
    词表并行嵌入层：将嵌入矩阵按词表维度切分到多块 GPU。

    核心逻辑：
    - 每块 GPU 只持有 vocab_size / tp_size 行的嵌入矩阵
    - 查表时先用 mask 过滤不属于自己范围的 token，再查表
    - AllReduce 汇总所有 GPU 的结果
    """

    def __init__(
        self,
        num_embeddings: int,    # 词表大小
        embedding_dim: int,     # 嵌入维度（= hidden_size）
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        # 每块 GPU 负责的词表范围
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank    # 起始 token ID
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition  # 结束 token ID
        # 嵌入矩阵只存储自己负责的部分
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """从完整嵌入矩阵中取出当前 rank 负责的部分。"""
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        """
        词表并行的嵌入查询。

        Args:
            x: [N] 的 token ID 张量

        Returns:
            [N, embedding_dim] 的嵌入向量
        """
        if self.tp_size > 1:
            # 步骤 1：创建 mask，标记哪些 token 属于当前 GPU 的范围
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # 将 token ID 偏移到本地索引（不在范围内的设为 0，避免越界）
            x = mask * (x - self.vocab_start_idx)
        # 步骤 2：查表（不属于本 GPU 的 token 查到 index 0 的嵌入，后面会置零）
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            # 步骤 3：将不属于本 GPU 的 token 的嵌入向量置零
            y = mask.unsqueeze(1) * y
            # 步骤 4：AllReduce（求和）—— 每个 token 只有一个 GPU 返回非零值
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    """
    并行语言模型头：将隐藏状态映射到整个词表的 logits。

    继承自 VocabParallelEmbedding，复用其权重和 weight_loader。
    通常与 Embedding 层共享权重（weight tying）。

    与 Embedding 的区别：
    1. 计算方向相反：Embedding 是查表，LM Head 是矩阵乘法
    2. 汇总方式不同：Embedding 用 AllReduce（求和），LM Head 用 Gather（拼接）
       因为 LM Head 的每个分片输出的是不同 token 的 logit，需要拼接
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias    # LM Head 通常不使用偏置
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        """
        计算 logits。

        Args:
            x: [N, hidden_size] 的隐藏状态张量

        Returns:
            logits: [batch_size, vocab_size] 的 logits 张量
                    （prefill 时只返回每个序列最后一个 token 的 logits）
        """
        context = get_context()
        if context.is_prefill:
            # 优化：prefill 时只取每个序列最后一个 token 的隐藏状态
            # cu_seqlens_q[1:] - 1 给出每个序列在 packed 输入中的最后一个位置
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()

        # 矩阵乘法：logits = x @ weight.T
        logits = F.linear(x, self.weight)

        if self.tp_size > 1:
            # 用 gather 将所有 GPU 的部分 logits 汇集到 rank 0
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)    # 所有 rank → rank 0
            # rank 0 拼接所有分片的 logits
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
