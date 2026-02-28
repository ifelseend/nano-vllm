"""
采样参数（SamplingParams）—— 控制文本生成的行为。

在大语言模型（LLM）推理中，模型输出的是一个词表大小的概率分布（logits），
我们需要从中"采样"出下一个 token。采样参数决定了如何从这个分布中抽样。

关键概念：
- temperature（温度）：控制采样的随机性。
    - temperature 越高（如 1.0），分布越平坦，生成越随机/多样；
    - temperature 越低（如 0.1），分布越尖锐，生成越确定/保守；
    - temperature = 0 就是贪心解码（greedy），总是选概率最大的 token。
      本项目不支持 temperature=0，因为底层使用了 Gumbel-Max 采样技巧。
- max_tokens：最多生成多少个 token（即输出长度上限）。
- ignore_eos：是否忽略结束符（End Of Sequence）。
    - 如果为 True，即使模型输出了 EOS token 也不停止，继续生成。
    - 常用于 benchmark 场景，确保生成固定长度的输出。
"""

from dataclasses import dataclass


@dataclass
class SamplingParams:
    """采样参数的数据类。"""

    temperature: float = 1.0     # 温度参数，默认 1.0（标准采样）
    max_tokens: int = 64         # 最大生成 token 数，默认 64
    ignore_eos: bool = False     # 是否忽略结束符，默认 False（遇到 EOS 就停）

    def __post_init__(self):
        """参数校验：dataclass 初始化后自动调用。"""
        # 本项目的 Sampler 使用 Gumbel-Max 技巧实现采样，
        # 该技巧需要除以 temperature，所以 temperature 不能为 0
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
