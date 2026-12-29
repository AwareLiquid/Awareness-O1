"""Continue training the O1-Qwen05 MT-LNN adapter from its 500-step checkpoint.

Based on AwareLiquid/O1 train_llama_mt_adapter.py (same architecture / data recipe),
with optimizer-step accounting, cosine LR schedule, periodic validation PPL,
checkpointing and automatic resume from the latest checkpoint in out_dir.
"""
import argparse
import json
import math
import os
import sys
import time
import datetime

import torch
from torch.utils.data import DataLoader

O1_REPO = r"E:\GitHub\AwareLiquid\O1"
sys.path.insert(0, O1_REPO)

from mt_lnn.llama_adapter import (  # noqa: E402
    attach_adapters_from_checkpoint,
    count_trainable_parameters,
    load_adapter_state,
)


def log(msg, log_path=None):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class _DictDS(torch.utils.data.Dataset):
    def __init__(self, input_ids, labels):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self):
        return int(self.input_ids.shape[0])

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i], "labels": self.labels[i]}


def _load_texts(args, split):
    import pandas as pd

    path = os.path.join(args.data_dir, f"{split}-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    return [t for t in df["text"].tolist() if isinstance(t, str) and t.strip()]


def _tokenize_chunks(tokenizer, texts, seq_len):
    ids = []
    for t in texts:
        ids.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
        ids.append(tokenizer.eos_token_id)
    total = (len(ids) // seq_len) * seq_len
    ids = ids[:total]
    chunks = [ids[i:i + seq_len] for i in range(0, total, seq_len)]
    t = torch.tensor(chunks, dtype=torch.long)
    return t, t.clone()


def build_lm_dataset(tokenizer, args):
    x, y = _tokenize_chunks(tokenizer, _load_texts(args, "train"), args.seq_len)
    return _DictDS(x, y)


def build_val_loader(tokenizer, args):
    x, y = _tokenize_chunks(tokenizer, _load_texts(args, "validation"), args.seq_len)
    return DataLoader(_DictDS(x, y), batch_size=args.batch, shuffle=False)


@torch.no_grad()
def evaluate(model, loader, device, dtype, max_batches=0):
    model.eval()
    total_nll, n_tokens = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=device == "cuda", dtype=dtype):
            out = model(**batch)
        n = batch["labels"].numel()
        total_nll += out.loss.item() * n
        n_tokens += n
    model.train()
    return math.exp(total_nll / max(n_tokens, 1)), n_tokens


def save_checkpoint(model, base_args, total_step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "step": total_step,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if "mt_adapter" in k or "lora_" in k
        },
        "args": base_args,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    log(f"saved checkpoint {path} ({os.path.getsize(path)/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=r"E:\Models\base\Qwen2.5-0.5B-Instruct")
    ap.add_argument("--init_adapter", default=r"E:\Models\AwareLiquid\O1-Qwen05-Adapter\llama_mt_adapter_000500.pt")
    ap.add_argument("--out_dir", default=r"E:\GitHub\_training\qwen05_mt_continue")
    ap.add_argument("--data_dir", default=r"E:\GitHub\_training\data\wikitext-2-raw-v1")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000, help="additional optimizer steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=0, help="0 = full validation")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.log")
    log(f"args: {vars(args)}", log_path)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32
    )
    log(f"device={device} dtype={dtype} torch={torch.__version__}", log_path)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        device_map=None,
        use_kernels=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # find latest resumable checkpoint
    ckpts = sorted(
        [f for f in os.listdir(args.out_dir) if f.startswith("llama_mt_adapter_") and f.endswith(".pt")]
    )
    if ckpts:
        resume_path = os.path.join(args.out_dir, ckpts[-1])
    else:
        resume_path = args.init_adapter

    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    base_args = dict(ckpt.get("args", {}))
    log(f"resume from {resume_path} (step={ckpt.get('step')}, ckpt args={base_args})", log_path)
    wrapped = attach_adapters_from_checkpoint(model, ckpt)
    log(f"wrapped layers: {wrapped}", log_path)
    info = load_adapter_state(model, resume_path, strict=False)
    unexpected = [k for k in info["unexpected"] if "mt_adapter" in k or "lora_" in k]
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys: {unexpected[:8]}")
    start_total_step = int(ckpt.get("step", 0))
    model.to(device)
    model.train()
    trainable = count_trainable_parameters(model)
    total = sum(p.numel() for p in model.parameters())
    log(f"trainable {trainable:,} / {total:,} ({100*trainable/total:.3f}%)", log_path)

    lm_ds = build_lm_dataset(tokenizer, args)
    log(f"train chunks: {len(lm_ds)}", log_path)
    val_loader = build_val_loader(tokenizer, args)
    log(f"val chunks: {len(val_loader.dataset)}", log_path)
    loader = DataLoader(lm_ds, batch_size=args.batch, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(args.seed))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if dtype == torch.float16 else None

    def lr_for(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    log(f"evaluating initial adapter PPL ...", log_path)
    ppl, ntok = evaluate(model, val_loader, device, dtype, args.eval_batches)
    log(f"initial val PPL = {ppl:.4f} over {ntok} tokens", log_path)
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"total_step": start_total_step, "phase": "resume_init", "val_ppl": ppl, "tokens": ntok}) + "\n")

    # advance data iterator roughly consistent with start step
    micro_per_step = args.grad_accum
    total_steps = args.steps
    opt_step = 0
    micro_idx = 0
    accum = 0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    running_loss = 0.0
    loss_count = 0
    data_iter = iter(loader)
    epoch = 0

    while opt_step < total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            data_iter = iter(loader)
            batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=dtype):
            out = model(**batch)
            loss = out.loss / micro_per_step
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running_loss += float(out.loss.item())
        loss_count += 1
        micro_idx += 1
        accum += 1
        if accum == micro_per_step:
            cur_lr = lr_for(opt_step)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            accum = 0
            total_step = start_total_step + opt_step
            if opt_step % args.log_every == 0:
                elapsed = time.time() - t_start
                toks = opt_step * args.batch * args.grad_accum * args.seq_len
                avg_loss = running_loss / max(1, loss_count)
                log(f"opt_step {opt_step}/{total_steps} (total {total_step}) | loss {avg_loss:.4f} | lr {cur_lr:.2e} | {toks/elapsed:.0f} tok/s | elapsed {elapsed:.0f}s | epoch {epoch}", log_path)
                running_loss = 0.0
                loss_count = 0
            if opt_step % args.save_every == 0:
                save_checkpoint(model, base_args, total_step, os.path.join(args.out_dir, f"llama_mt_adapter_{total_step:06d}.pt"))
            if args.eval_every and opt_step % args.eval_every == 0:
                ppl, ntok = evaluate(model, val_loader, device, dtype, args.eval_batches)
                log(f"opt_step {opt_step} (total {total_step}) | val PPL {ppl:.4f} ({ntok} tokens)", log_path)
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"total_step": total_step, "opt_step": opt_step, "phase": "train", "val_ppl": ppl, "tokens": ntok}) + "\n")

    final_total = start_total_step + total_steps
    save_checkpoint(model, base_args, final_total, os.path.join(args.out_dir, f"llama_mt_adapter_{final_total:06d}.pt"))
    log(f"training complete: total_step {final_total} elapsed {time.time()-t_start:.0f}s", log_path)


if __name__ == "__main__":
    main()
