"""Train Matheus GPT 6.3 Astra Opus (tiny char-level GPT) on open Python code."""
import json
import math
import time
from pathlib import Path

import torch

from model import Config, GPT

torch.manual_seed(1337)
torch.set_num_threads(2)

DATA = Path("data")
OUT = Path("model")
OUT.mkdir(exist_ok=True)

chars = (DATA / "chars.txt").read_text(encoding="utf-8")
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

train_ids = encode((DATA / "train.txt").read_text(encoding="utf-8"))
val_ids = encode((DATA / "val.txt").read_text(encoding="utf-8"))
train_t = torch.tensor(train_ids, dtype=torch.long)
val_t = torch.tensor(val_ids, dtype=torch.long)

cfg = Config(vocab_size=len(chars), n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1)
model = GPT(cfg)
n_params = sum(p.numel() for p in model.parameters())
print(f"params={n_params:,} vocab={len(chars)} train_tokens={len(train_ids):,} val_tokens={len(val_ids):,}", flush=True)

MAX_STEPS = 4000
BATCH = 24
LR = 3e-3
WARMUP = 200
EVAL_EVERY = 500
EVAL_ITERS = 20
CLIP = 1.0

opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)

def get_batch(split, gen):
    t = train_t if split == "train" else val_t
    ix = torch.randint(len(t) - cfg.block_size - 1, (BATCH,), generator=gen)
    x = torch.stack([t[i:i + cfg.block_size] for i in ix])
    y = torch.stack([t[i + 1:i + 1 + cfg.block_size] for i in ix])
    return x, y

gen = torch.Generator().manual_seed(1234)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(split, gen)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    ratio = (step - WARMUP) / max(1, MAX_STEPS - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))))

t0 = time.time()
best_val = float("inf")
model.train()
for step in range(MAX_STEPS):
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = get_batch("train", gen)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    opt.step()

    if step % 50 == 0:
        dt = time.time() - t0
        print(f"step {step:5d} | lr {lr:.5f} | train loss {loss.item():.4f} | {dt:6.1f}s", flush=True)

    if step % EVAL_EVERY == 0 or step == MAX_STEPS - 1:
        ev = estimate_loss()
        marker = ""
        if ev["val"] < best_val:
            best_val = ev["val"]
            torch.save({
                "model": model.state_dict(),
                "config": vars(cfg),
                "chars": chars,
                "step": step,
                "val_loss": best_val,
            }, OUT / "matheus-gpt-6.3-astra-opus.pt")
            marker = " *saved*"
        print(f"[eval] step {step:5d} | train {ev['train']:.4f} | val {ev['val']:.4f}{marker}", flush=True)

torch.save({
    "model": model.state_dict(),
    "config": vars(cfg),
    "chars": chars,
    "step": MAX_STEPS - 1,
    "val_loss": best_val,
}, OUT / "final.pt")
meta = {
    "name": "Matheus GPT 6.3 Astra Opus",
    "architecture": "char-level transformer (GPT)",
    "parameters": n_params,
    "layers": cfg.n_layer,
    "heads": cfg.n_head,
    "embedding_size": cfg.n_embd,
    "context": cfg.block_size,
    "vocab_size": cfg.vocab_size,
    "steps": MAX_STEPS,
    "batch_size": BATCH,
    "val_loss": best_val,
    "top1_accuracy_estimate": math.exp(-best_val),
    "training_data": "CPython 3.12 standard library source code (PSF license, open source)",
    "train_chars": len(train_ids),
    "val_chars": len(val_ids),
    "train_seconds": round(time.time() - t0, 1),
}
(OUT / "model_card.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("DONE", json.dumps(meta, ensure_ascii=False), flush=True)
