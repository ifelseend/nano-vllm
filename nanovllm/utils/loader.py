"""
模型权重加载器（Model Weight Loader）—— 从 HuggingFace safetensors 文件加载权重。

== 背景知识 ==

HuggingFace 模型通常以 safetensors 格式存储权重：
- 一个或多个 .safetensors 文件，包含序列化的权重张量
- 一个 model.safetensors.index.json 文件，记录每个权重在哪个文件中

加载权重到 nano-vllm 模型的挑战：
1. **名称映射**：HuggingFace 的权重名称（如 gate_proj.weight）需要映射到
   nano-vllm 的内部结构（如 gate_up_proj.weight + loaded_shard_id="gate"）
2. **张量并行分片**：每块 GPU 只需要加载自己对应的那部分权重
3. **合并投影**：有些权重需要合并（如 gate + up → gate_up，q + k + v → qkv）

== 加载流程 ==
1. 解析模型中每个参数的 "packed_modules"（合并映射关系）
2. 遍历 safetensors 文件中的所有权重
3. 对每个权重：
   a. 查找对应的模型参数（可能涉及名称映射）
   b. 确定 loaded_shard_id（如果是合并投影的一部分）
   c. 调用参数的 weight_loader 方法加载（weight_loader 负责 TP 切分）
"""

import os
import json
import torch
from safetensors.torch import load_file    # 高效的权重加载库
from nanovllm.models.qwen3 import Qwen3ForCausalLM


def get_name_mapping(model: Qwen3ForCausalLM):
    """
    构建权重名称映射表。

    HuggingFace 模型中的 q_proj、k_proj、v_proj 是独立的层，
    但在 nano-vllm 中被合并为 qkv_proj（QKVParallelLinear）。
    类似地，gate_proj 和 up_proj 被合并为 gate_up_proj。

    本函数扫描模型的 packed_modules 配置，构建从 HuggingFace 权重名
    到 nano-vllm 参数名 + shard_id 的映射。

    Returns:
        name_mapping: dict，key = HuggingFace 权重名（不含 .weight/.bias），
                      value = (nano-vllm 参数名后缀, shard_id)

    示例：
        "q_proj" → ("qkv_proj", "q")
        "gate_proj" → ("gate_up_proj", 0)
    """
    name_mapping = {}

    for name, module in model.named_modules():
        # packed_modules 是一个列表，如 ["q_proj", "k_proj", "v_proj"]
        packed_modules = getattr(module, "packed_modules", None)
        if packed_modules is None:
            continue
        for shard_id, subname in enumerate(packed_modules):
            # 例如：module name = "model.layers.0.self_attn.qkv_proj"
            # packed_modules = ["q_proj", "k_proj", "v_proj"]
            # "q_proj" → ("qkv_proj", "q" 或 0)
            suffix = name.rsplit(".", 1)[-1]   # 取最后一节，如 "qkv_proj"
            name_mapping[subname] = (suffix, shard_id)

    return name_mapping


def load_model(model: Qwen3ForCausalLM, model_path: str):
    """
    从 HuggingFace 目录加载模型权重。

    Args:
        model: 已初始化的 Qwen3ForCausalLM 模型（权重为随机值）
        model_path: 模型目录路径（包含 safetensors 文件和 index.json）

    加载流程：
    1. 解析 index.json，获取每个权重在哪个 safetensors 文件中
    2. 构建名称映射表（HuggingFace 名 → nano-vllm 名）
    3. 对每个 safetensors 文件：
       a. 加载文件中的所有权重
       b. 遍历每个权重，查找对应的模型参数
       c. 调用 weight_loader 加载（处理 TP 切分）
    """
    # 1. 读取 weight_map：记录每个权重在哪个文件中
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]  # {"权重名": "文件名"}
    else:
        # 如果只有一个 safetensors 文件（小模型）
        weight_map = None

    # 2. 构建名称映射（处理合并投影）
    name_mapping = get_name_mapping(model)

    # 3. 确定需要加载的文件列表（去重）
    if weight_map:
        files = set(weight_map.values())
    else:
        files = {f for f in os.listdir(model_path) if f.endswith('.safetensors')}

    # 构建模型参数的快速查找字典
    params_dict = dict(model.named_parameters())

    # 4. 逐文件加载
    for filename in files:
        filepath = os.path.join(model_path, filename)
        weights = load_file(filepath, device="cuda")   # 直接加载到 GPU

        for weight_name, loaded_weight in weights.items():
            # 处理名称映射（如 q_proj → qkv_proj）
            shard_id = None
            # 从权重名中提取模块短名（如 "model.layers.0.self_attn.q_proj.weight" → "q_proj"）
            short_name = weight_name.rsplit(".", 1)[0].rsplit(".", 1)[-1]

            if short_name in name_mapping:
                # 需要名称映射的权重（合并投影）
                mapped_suffix, shard_id = name_mapping[short_name]
                # 将原始名称中的 short_name 替换为映射后的名称
                weight_name = weight_name.replace(short_name, mapped_suffix)

            # 查找对应的模型参数
            param = params_dict.get(weight_name)
            if param is None:
                continue    # 跳过模型中不存在的权重（如某些未使用的偏置）

            # 调用参数的 weight_loader 方法加载
            # weight_loader 会处理张量并行的切分逻辑
            if shard_id is not None:
                param.weight_loader(param, loaded_weight, shard_id)
            else:
                param.weight_loader(param, loaded_weight)
