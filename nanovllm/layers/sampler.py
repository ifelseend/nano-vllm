"""
Sampler（采样器）—— 从 logits 中采样下一个 token。

== 采样流程 ==
1. 将 logits 除以温度（temperature）：调整分布的平坦程度
2. 对调整后的 logits 做 softmax 得到概率分布
3. 使用 Gumbel-Max 技巧高效采样

== Gumbel-Max 技巧 ==

传统的 multinomial 采样需要计算 CDF（累积分布函数），效率较低。
Gumbel-Max 技巧提供了等价但更高效的采样方式：

    token = argmax(log(probs) + Gumbel(0, 1))
          = argmax(log(probs) - log(-log(U)))    # U ~ Uniform(0, 1)
          = argmax(log(probs / Exp(1)))           # 数学等价变换
          = argmax(probs / Exp(1))                # log 是单调函数，可省略

其中 Exp(1) 是均值为 1 的指数分布。

所以代码实现为：
    probs.div_(exponential(1)).argmax()

这个技巧的好处：
1. 避免了 multinomial 的 CDF 计算
2. argmax 在 GPU 上非常高效
3. 容易被 torch.compile 优化
"""

import torch
from torch import nn


class Sampler(nn.Module):
    """从 logits 中采样下一个 token 的采样器。"""

    def __init__(self):
        super().__init__()

    @torch.compile    # 编译优化：融合 softmax + 采样为一个高效 kernel
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        """
        温度采样 + Gumbel-Max 技巧。

        Args:
            logits: [batch_size, vocab_size] 的 logits 张量（模型原始输出）
            temperatures: [batch_size] 的温度张量（每个序列可能有不同温度）

        Returns:
            sample_tokens: [batch_size] 的 int64 张量，每个元素是采样得到的 token ID
        """
        # 1. 温度调整：logits / temperature
        #    unsqueeze(1) 将 temperatures 从 [B] 扩展为 [B, 1] 以便广播
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))

        # 2. Softmax：logits → 概率分布
        probs = torch.softmax(logits, dim=-1)

        # 3. Gumbel-Max 采样：probs / Exp(1) 然后取 argmax
        #    exponential_(1) 原地生成均值为 1 的指数分布样本
        #    clamp_min_(1e-10) 防止除以 0
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
