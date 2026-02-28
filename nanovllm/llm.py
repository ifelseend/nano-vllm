"""
LLM 类 —— 用户直接使用的推理接口。

这是一个非常薄的包装层，LLM 类直接继承自 LLMEngine，没有添加任何额外功能。
这样设计的目的是与 vLLM 的 API 保持一致：用户通过 LLM 类来创建推理引擎。

使用示例：
    llm = LLM("/path/to/model", enforce_eager=True)
    outputs = llm.generate(["Hello"], SamplingParams(temperature=0.6))
"""

from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    """LLM 推理引擎的用户接口，继承自 LLMEngine，功能完全一致。"""
    pass
