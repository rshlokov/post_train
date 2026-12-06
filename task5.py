
import gc
import itertools

import numpy as np
import torch
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer

from basic_functions import evaluate, extract_answer, format_ok, is_correct, pass_at_k
from task3 import FEWSHOT_PREFIX, STOP
from task4 import add_lora
from vllm_utils import generate, make_llm, save_lora_for_vllm

BASE = "Qwen/Qwen3-0.6B-Base"
SFT = "sft_merged"
KS = [1, 2, 4, 8, 16, 32, 64]


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def set_lora_scale(loras, scale):
    for m in loras.values():
        m.scaling = scale


def token_logprobs(model, input_ids, mask):
    """log pi(x_{t+1} | x_{<=t}) for every position, shape [b, L-1]."""
    logits = model(input_ids=input_ids, attention_mask=mask).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)


def make_batch(seqs, pad_id, device="cuda"):
    """seqs: list of (prompt_ids, completion_ids, advantage)."""
    max_len = max(len(p) + len(c) for p, c, _ in seqs)
    ids, mask, comp = [], [], []
    for p, c, _ in seqs:
        n, pad = len(p) + len(c), max_len - len(p) - len(c)
        ids.append(p + c + [pad_id] * pad)
        mask.append([1] * n + [0] * pad)
        # position t predicts token t+1, so completion targets are positions len(p)-1 .. n-2
        comp.append([0] * (len(p) - 1) + [1] * len(c) + [0] * pad)
    adv = torch.tensor([a for _, _, a in seqs], device=device, dtype=torch.float32)[:, None]
    t = lambda x, dt=torch.long: torch.tensor(x, device=device, dtype=dt)
    return t(ids), t(mask), t(comp, torch.float32), adv


def train(dataset, model_path=SFT, stop=None, beta=0.04, temperature=1.0, std_norm=True,
          r=16, alpha=32, lr=1e-4, G=8, B=8, micro_bs=2, eps=0.2, steps=80,
          eval_every=25, n_eval=200, run_name="task5-grpo", adapter_dir="adapters/grpo",
          gpu_mem=0.35):
    torch.manual_seed(0)
    llm = make_llm(model_path, gpu_memory_utilization=gpu_mem, max_lora_rank=r)

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loras = add_lora(model, r, alpha)
    params = [p for m in loras.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    rl = dataset["rl_train"].shuffle(seed=0)
    order = itertools.cycle(range(len(rl)))
    val = dataset["dev"].select(range(n_eval))
    lora_ids = itertools.count(1)

    run = wandb.init(project="hw4-post-train", name=run_name, config=dict(
        model=model_path, beta=beta, temperature=temperature, std_norm=std_norm,
        r=r, alpha=alpha, lr=lr, G=G, B=B, eps=eps, steps=steps, gpu_mem=gpu_mem))

    def save_adapter():
        return save_lora_for_vllm({n: (m.A, m.B) for n, m in loras.items()}, adapter_dir,
                                  scaling=alpha / r, base_model_name_or_path=model_path)

    model.train()
    for step in range(steps + 1):
        path, lora_id = save_adapter(), next(lora_ids)

        if step % eval_every == 0 or step == steps:
            res = evaluate(llm, val, stop=stop, lora_path=path, lora_id=lora_id)
            run.log({"val/greedy_acc": res["greedy_acc"], "val/pass@1": res["pass@1 (n=4)"],
                     "val/format_ok": res["format_ok"], "val/repetition_rate": res["repetition_rate"],
                     "val/mean_length": res["mean_length"]}, step=step)
            print(step, res)
        if step == steps:
            break

        groups, stats = [], []
        while len(groups) < B:
            batch = rl.select([next(order) for _ in range(B)])
            outs = generate(llm, batch["question"], n=G, temperature=temperature, max_tokens=512,
                            stop=stop, lora_path=path, lora_id=lora_id)
            for q, gold, samples in zip(batch["question"], batch["answer"], outs):
                fmt = np.array([format_ok(s["text"], s["finish_reason"]) for s in samples])
                corr = np.array([is_correct(extract_answer(s["text"]), gold) for s in samples])
                rew = (fmt & corr).astype(np.float32)
                stats.append([rew.mean(), rew.all(), not rew.any(), fmt.mean(), corr.mean(),
                              np.mean([len(s["token_ids"]) for s in samples])])
                if 0 < rew.sum() < G:
                    adv = rew - rew.mean()
                    if std_norm:
                        adv = adv / (rew.std() + 1e-6)
                    p_ids = tok(q).input_ids
                    groups.append([(p_ids, s["token_ids"], a) for s, a in zip(samples, adv)])
        seqs = [x for g in groups[:B] for x in g]

        # ---- one policy update on the collected batch ----
        n_tok = sum(len(c) for _, c, _ in seqs)
        kl_sum, loss_sum = 0.0, 0.0
        oom = False
        try:
            for i in range(0, len(seqs), micro_bs):
                ids, mask, comp, adv = make_batch(seqs[i:i + micro_bs], tok.pad_token_id)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    set_lora_scale(loras, 0.0)  # LoRA off = reference (SFT) policy
                    ref = token_logprobs(model, ids, mask)
                    set_lora_scale(loras, alpha / r)
                with torch.autocast("cuda", dtype=torch.float16):
                    logp = token_logprobs(model, ids, mask)
                # one update per batch, so pi_old = pi_theta at this point: ratio == 1, but its gradient is right
                ratio = torch.exp(logp - logp.detach())
                pg = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
                kl = torch.exp(ref - logp) - (ref - logp) - 1
                loss = -((pg - beta * kl) * comp).sum() / n_tok
                scaler.scale(loss).backward()
                kl_sum += (kl * comp).sum().item()
                loss_sum += loss.item()
        except torch.OutOfMemoryError:
            oom = True

        logs = {"train/oom_skipped": int(oom)}
        if oom:
            # Drop this batch instead of crashing the run. Cleanup is done outside `except`,
            # because the exception's traceback keeps the failed pass's tensors alive until it ends.
            set_lora_scale(loras, alpha / r)  # the error may have hit while LoRA was switched off
            opt.zero_grad(set_to_none=True)
            ids = mask = comp = adv = ref = logp = ratio = pg = kl = loss = None
            free_gpu()
            print(f"step {step}: out of memory, batch skipped")
        else:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            logs.update({"train/kl": kl_sum / n_tok, "train/loss": loss_sum})

        s = np.array(stats, dtype=np.float64).mean(0)
        logs.update({"train/reward": s[0], "train/frac_all_correct": s[1], "train/frac_all_wrong": s[2],
                     "train/format_ok": s[3], "train/accuracy": s[4], "train/mean_length": s[5]})
        run.log(logs, step=step)

    path = save_adapter()
    run.finish()
    del llm, model, opt, loras, params
    free_gpu()
    return path


def passk_curve(llm, problems, n=64, **kw):
    outs = generate(llm, problems["question"], n=n, temperature=0.6, top_p=0.95, max_tokens=512, **kw)
    cs = [sum(is_correct(extract_answer(s["text"]), g) for s in samples)
          for samples, g in zip(outs, problems["answer"])]
    return [float(np.mean([pass_at_k(n, c, k) for c in cs])) for k in KS]


def greedy_texts(llm, problems, **kw):
    return [o[0]["text"] for o in generate(llm, problems["question"], temperature=0.0, max_tokens=512, **kw)]


def compare(dataset, grpo_path, n_passk=300, n_examples=5):
    """Base (few-shot) vs SFT vs GRPO on test: metrics, pass@k curves and example prompts."""
    test = dataset["test"]
    sub = test.select(range(n_passk))
    results, curves, greedy = {}, {}, {}

    # SFT and GRPO share one engine: GRPO = SFT weights + LoRA
    llm = make_llm(SFT, gpu_memory_utilization=0.8)
    for name, kw in [("sft", {}), ("grpo", dict(lora_path=grpo_path, lora_id=1))]:
        results[name] = evaluate(llm, test, **kw)
        curves[name] = passk_curve(llm, sub, **kw)
        greedy[name] = greedy_texts(llm, test, **kw)
    del llm
    free_gpu()

    llm = make_llm(BASE, gpu_memory_utilization=0.8)
    few = {"question": [FEWSHOT_PREFIX + q for q in test["question"]], "answer": test["answer"]}
    results["base"] = evaluate(llm, test, prefix=FEWSHOT_PREFIX, stop=STOP)
    curves["base"] = passk_curve(llm, {k: v[:n_passk] for k, v in few.items()}, stop=STOP)
    greedy["base"] = greedy_texts(llm, few, stop=STOP)
    del llm
    free_gpu()

    run = wandb.init(project="hw4-post-train", name="task5-compare")
    names = ["base", "sft", "grpo"]
    metrics = list(results["grpo"])
    run.log({"test_metrics": wandb.Table(columns=["model"] + metrics,
                                         data=[[n] + [results[n][m] for m in metrics] for n in names])})
    run.log({"pass@k": wandb.plot.line_series(xs=KS, ys=[curves[n] for n in names], keys=names,
                                              title="pass@k on test", xname="k")})

    correct = {n: [is_correct(extract_answer(t), g) for t, g in zip(greedy[n], test["answer"])] for n in names}
    rows = []
    for kind, want_grpo in [("grpo right, base wrong", True), ("base right, grpo wrong", False)]:
        idx = [i for i in range(len(test)) if correct["grpo"][i] == want_grpo and correct["base"][i] != want_grpo]
        rows += [[kind, test[i]["question"], test[i]["answer"], greedy["base"][i], greedy["grpo"][i]]
                 for i in idx[:n_examples]]
    run.log({"examples": wandb.Table(columns=["kind", "question", "gold", "base", "grpo"], data=rows)})
    run.finish()

    for n in names:
        print(n, results[n], dict(zip(KS, curves[n])))
    return results, curves, rows
