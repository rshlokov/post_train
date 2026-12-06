
import itertools
import math
import random

import torch
import torch.nn as nn
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from basic_functions import evaluate, extract_answer
from vllm_utils import make_llm, save_lora_for_vllm

MODEL = "Qwen/Qwen3-0.6B-Base"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling


def add_lora(model, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    loras = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.split(".")[-1] in TARGETS:
            parent, child = name.rsplit(".", 1)
            loras[name] = LoRALinear(module, r, alpha)
            setattr(model.get_submodule(parent), child, loras[name])
    return loras


def merge_lora(model, loras):
    """Fold B @ A into the base weights and drop the wrappers (the result is the SFT model for RL)."""
    for name, m in loras.items():
        m.base.weight.data += m.scaling * (m.B @ m.A).to(m.base.weight.dtype)
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, m.base)


def make_batch(examples, tok, device):
    seqs = []
    for ex in examples:
        prompt = tok(ex["question"]).input_ids
        answer = tok(ex["answer"]).input_ids + [tok.eos_token_id]
        seqs.append((prompt + answer, [-100] * len(prompt) + answer))
    max_len = max(len(ids) for ids, _ in seqs)
    pad = lambda x, v: x + [v] * (max_len - len(x))
    input_ids = torch.tensor([pad(ids, tok.pad_token_id) for ids, _ in seqs], device=device)
    labels = torch.tensor([pad(lab, -100) for _, lab in seqs], device=device)
    mask = torch.tensor([pad([1] * len(ids), 0) for ids, _ in seqs], device=device)
    return input_ids, mask, labels


def main(dataset, r=16, alpha=32, lr=2e-4, batch_size=16, micro_bs=2,
         eval_every=200, n_eval=200, out_dir="sft_merged"):
    random.seed(0)
    torch.manual_seed(0)

    llm = make_llm(MODEL, gpu_memory_utilization=0.3, max_lora_rank=r)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
    model.config.use_cache = False
    loras = add_lora(model, r, alpha)
    params = [p for m in loras.values() for p in (m.A, m.B)]

    train = dataset["sft_train"].shuffle(seed=0)
    train_eval = train.select(range(n_eval))
    train_eval = {"question": train_eval["question"],
                  "answer": [extract_answer(a) for a in train_eval["answer"]]}
    val_eval = dataset["dev"].select(range(n_eval))

    accum = batch_size // micro_bs
    total_steps = len(train) // batch_size
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda")
    lora_ids = itertools.count(1)

    run = wandb.init(project="hw4-post-train", name="task4-sft",
                     config=dict(r=r, alpha=alpha, lr=lr, batch_size=batch_size, steps=total_steps))

    def run_eval(problems):
        path = save_lora_for_vllm({n: (m.A, m.B) for n, m in loras.items()},
                                  "adapters/sft", scaling=alpha / r, base_model_name_or_path=MODEL)
        return evaluate(llm, problems, lora_path=path, lora_id=next(lora_ids))

    def log_eval(step):
        logs = {}
        for split, problems in [("train", train_eval), ("val", val_eval)]:
            res = run_eval(problems)
            logs.update({
                f"{split}/greedy_acc": res["greedy_acc"],
                f"{split}/pass@1": res["pass@1 (n=4)"],
                f"{split}/format_ok": res["format_ok"],
                f"{split}/repetition_rate": res["repetition_rate"],
            })
        run.log(logs, step=step)

    model.train()
    for step in range(total_steps):
        if step % eval_every == 0:
            log_eval(step)

        batch = train.select(range(step * batch_size, (step + 1) * batch_size))
        loss_total = 0.0
        for i in range(0, batch_size, micro_bs):
            input_ids, mask, labels = make_batch(batch.select(range(i, i + micro_bs)), tok, "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss / accum
            scaler.scale(loss).backward()
            loss_total += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        run.log({"train/loss": loss_total, "lr": sched.get_last_lr()[0]}, step=step)

    log_eval(total_steps)

    # Саммари метрик 
    test_res = run_eval(dataset["test"])
    run.summary.update({f"test/{k}": v for k, v in test_res.items()})
    print("test", test_res)
    run.finish()
    # Сохранение итоговой модели
    merge_lora(model, loras)
    model.half().save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return llm, test_res
