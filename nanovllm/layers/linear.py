"""
张量并行线性层（Tensor Parallel Linear Layers）—— 支持多 GPU 并行计算的线性变换。

== 背景知识：张量并行（Tensor Parallelism） ==

大语言模型的权重矩阵非常大（如 hidden_size=4096，vocab_size=152000），
单块 GPU 可能放不下。张量并行将权重矩阵**按维度切分**到多块 GPU 上：

1. **Column Parallel（列并行）**：
   将权重矩阵 W 按**输出维度（列）**切分。
   每块 GPU 持有 W 的一部分列，各自独立计算，得到输出的一部分。
   用于 QKV 投影（输出是 Q/K/V 拼接）和 Gate/Up 投影。

   GPU 0: y0 = x @ W[:, :n/2]
   GPU 1: y1 = x @ W[:, n/2:]
   最终 y = [y0, y1]（无需通信）

2. **Row Parallel（行并行）**：
   将权重矩阵 W 按**输入维度（行）**切分。
   每块 GPU 持有 W 的一部分行，各自计算后通过 AllReduce 汇总结果。
   用于 O 投影和 Down 投影。

   GPU 0: z0 = x0 @ W[:n/2, :]
   GPU 1: z1 = x1 @ W[n/2:, :]
   最终 z = AllReduce(z0, z1)（需要一次 AllReduce 通信）

Megatron-LM 的设计模式：Column Parallel → 激活函数 → Row Parallel
这样一个完整的 FFN 层只需要 1 次 AllReduce 通信。

== 本模块的类层次 ==

LinearBase
├── ReplicatedLinear          # 不切分（用于小矩阵）
├── ColumnParallelLinear      # 按输出维度切分
│   ├── MergedColumnParallelLinear   # 多个输出合并后切分（如 gate+up）
│   └── QKVParallelLinear     # Q/K/V 合并后按头切分
└── RowParallelLinear         # 按输入维度切分 + AllReduce
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    """整除辅助函数，确保能整除（不能整除说明配置有误）。"""
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """
    所有线性层的基类。

    提供：
    - 创建权重参数（weight、bias）
    - 记录张量并行信息（切分维度 tp_dim、当前 rank、总 GPU 数）
    - 为每个参数附加 weight_loader 方法（用于加载分片权重）
    """

    def __init__(
        self,
        input_size: int,       # 输入维度
        output_size: int,      # 输出维度
        bias: bool = False,    # 是否使用偏置
        tp_dim: int | None = None,  # 张量并行的切分维度（0=列, 1=行）
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()         # 当前 GPU 的 rank
        self.tp_size = dist.get_world_size()   # GPU 总数

        # 创建权重参数
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        # 为 weight 附加 weight_loader 方法（权重加载时被调用）
        self.weight.weight_loader = self.weight_loader

        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    """
    复制式线性层 —— 每块 GPU 持有完整的权重副本（不切分）。

    适用于小矩阵，切分反而增加通信开销。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """直接复制完整权重。"""
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    """
    列并行线性层 —— 将权重矩阵按输出维度切分。

    每块 GPU 只持有 output_size / tp_size 列。
    前向计算时各 GPU 独立计算，无需通信。

    例如：output_size=4096, tp_size=2
    - GPU 0 持有权重的前 2048 列
    - GPU 1 持有权重的后 2048 列
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        # 权重实际大小是 (output_size/tp_size, input_size)
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """
        加载切分后的权重：从完整权重中取出当前 rank 对应的部分。

        对于列并行，沿 dim=0（输出维度）切分。
        """
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)    # 每个 rank 分到的大小
        start_idx = self.tp_rank * shard_size        # 当前 rank 的起始索引
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """
    合并列并行线性层 —— 将多个输出合并为一个矩阵，再按列切分。

    用于 FFN 的 Gate/Up 投影：
    - gate_proj 和 up_proj 有相同的输入但不同的功能
    - 合并后 output_sizes = [intermediate_size, intermediate_size]
    - 总输出维度 = 2 × intermediate_size
    - 切分后每个 GPU 持有 2 × intermediate_size / tp_size

    权重加载时需要知道 loaded_shard_id（0 = gate, 1 = up），
    才能将权重放到正确的位置。
    """

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes    # 每个子模块的输出大小列表
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        """
        加载合并矩阵中某个子模块的权重。

        Args:
            param: 合并后的完整参数
            loaded_weight: 子模块的完整权重
            loaded_shard_id: 子模块的索引（如 0=gate, 1=up）
        """
        param_data = param.data
        # 计算当前子模块在合并参数中的偏移量
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        # 取出合并参数中的对应区域
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # 从完整权重中取出当前 rank 的分片
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    """
    QKV 并行线性层 —— 将 Q/K/V 三个投影合并为一个矩阵，再按注意力头切分。

    这是 Transformer 注意力层最常用的模式：
    - Q 投影：hidden_size → num_heads × head_size
    - K 投影：hidden_size → num_kv_heads × head_size
    - V 投影：hidden_size → num_kv_heads × head_size

    合并后的输出维度 = (num_heads + 2 × num_kv_heads) × head_size
    张量并行时按注意力头数切分（而非简单按维度切分）。

    GQA（Grouped Query Attention）：num_kv_heads < num_heads，
    即多个 Q 头共享一组 KV 头，减少 KV Cache 大小。
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)          # 每个 rank 的 Q 头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)    # 每个 rank 的 KV 头数
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        """
        加载 Q/K/V 某一个的权重。

        Args:
            loaded_shard_id: "q" / "k" / "v"，标识要加载的是哪个投影
        """
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]

        # 计算每个投影在合并参数中的偏移和大小
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:  # "v"
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size

        # 取出合并参数中的对应区域
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # 从完整权重中取出当前 rank 的分片
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    """
    行并行线性层 —— 将权重矩阵按输入维度切分 + AllReduce。

    每块 GPU 只持有 input_size / tp_size 行。
    前向计算后需要一次 AllReduce 将所有 GPU 的结果相加。

    例如：W 形状为 [out_size, in_size]，tp_size=2
    - GPU 0 持有 W[:, :in_size/2]，计算 y0 = x0 @ W0.T
    - GPU 1 持有 W[:, in_size/2:]，计算 y1 = x1 @ W1.T
    - AllReduce: y = y0 + y1

    注意 bias 只在 rank 0 上加（因为 AllReduce 会把所有 rank 的结果加起来）。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        # 权重实际大小是 (output_size, input_size/tp_size)
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """从完整权重中取出当前 rank 对应的行。"""
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 每个 rank 独立计算（bias 只加在 rank 0 上）
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)    # AllReduce：将所有 rank 的 y 相加
        return y
