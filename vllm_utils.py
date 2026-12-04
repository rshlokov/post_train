
"""
Helper functions fro vLLM with LoRA support

Pipeline:
  * vLLM keeps its own copy of the frozen base weights (fp16) and applies trained LoRA adapter on the fly.
  * Before generation, export the adapter using `save_lora_for_vllm` on disk and
    pass its path to `generate` with a NEW integer `lora_id`.
    vLLM caches adapters by id, so reusing an id keeps generating with this id's weights.
"""

import json
import os

import torch
from safetensors.torch import save_file


def make_llm(
    model_name_or_path: str, gpu_memory_utilization: float = 0.3,
    max_model_len: int = 1024, max_lora_rank: int = 16,
    enable_lora: bool = True, seed: int = 0, enforce_eager: bool = False
):
    """Create a vLLM engine that occupies a specified part of GPU.

    gpu_memory_utilization is the fraction of the whole GPU vLLM can take (weights + KV cache).
    max_lora_rank must be >= trained LoRA rank.
    """
    from vllm import LLM

    return LLM(
        model=model_name_or_path, dtype="float16", gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len, enable_lora=enable_lora, max_lora_rank=max_lora_rank,
        max_loras=1, seed=seed, enforce_eager=enforce_eager
    )


def generate(
    llm, prompts, n: int = 1, temperature: float = 0.0,
    top_p: float = 1.0, max_tokens: int = 512,
    stop=None, seed=None, lora_path=None, lora_id=None
):
    """Sample n completions for every prompt.

    Returns a list (one entry per prompt) of lists (one entry per sample) of dicts:
        {"text": str, "token_ids": list[int], "finish_reason": "stop" | "length"}
    finish_reason == "length" means the completion was truncated at max_tokens.
    Make sure to `token_ids` (not a re-tokenization of `text`) when you compute log-probs for GRPO.
    Pass lora_path=None to sample from the base weights only.
    """
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    if temperature == 0.0:
        assert n == 1, "greedy decoding with n > 1 returns n identical samples"

    params = SamplingParams(
        n=n, temperature=temperature, top_p=top_p,
        max_tokens=max_tokens, stop=stop, seed=seed
    )
    lora_request = None
    if lora_path is not None:
        assert lora_id is not None and lora_id >= 1, "use a new positive integer id for every new adapter"
        lora_request = LoRARequest(f"adapter-{lora_id}", lora_id, lora_path)

    outputs = llm.generate(prompts, params, lora_request=lora_request, use_tqdm=False)
    return [[
        {"text": c.text, "token_ids": list(c.token_ids), "finish_reason": c.finish_reason}
        for c in out.outputs
    ] for out in outputs]


def save_lora_for_vllm(
    lora_weights: dict, out_dir: str, scaling: float, base_model_name_or_path: str = ""
):
    """Export LoRA weights in the adapter format vLLM reads.

    lora_weights: {module_name: (A, B)} for every linear layer you adapted, where
        module_name is the layer's name in model.named_modules(), e.g. "model.layers.0.self_attn.q_proj",
        A has shape [r, in_features] and B has shape [out_features, r],
        so that the adapted layer computes  y = x W^T + scaling * (x A^T) B^T.
    scaling: the factor your LoRA applies to B @ A (usually alpha / r). It is folded into B here.
    """

    os.makedirs(out_dir, exist_ok=True)
    ranks = {tuple(A.shape)[0] for A, _ in lora_weights.values()}
    assert len(ranks) == 1, f"all adapters must have the same rank, got {ranks}"

    r = ranks.pop()
    tensors, targets = {}, set()
    for name, (A, B) in lora_weights.items():
        assert A.dim() == 2 and B.dim() == 2 and A.shape[0] == r and B.shape[1] == r, (name, A.shape, B.shape)
        prefix = f"base_model.model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = A.detach().float().to(torch.float16).cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = (B.detach().float() * scaling).to(torch.float16).cpu().contiguous()
        targets.add(name.split(".")[-1])

    save_file(tensors, os.path.join(out_dir, "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model_name_or_path,
        "r": r, "lora_alpha": r,  # alpha / r = 1 because `scaling` is already folded into B
        "target_modules": sorted(targets), "lora_dropout": 0.0, "bias": "none",
        "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
        "modules_to_save": None, "inference_mode": True,
    }

    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    return out_dir
