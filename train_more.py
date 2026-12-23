"""Continue training Matheus GPT 6.3 Astra Opus with Portuguese chat data.

Loads the code-only checkpoint (model/backup-code-only.pt), mixes code
(data/train.txt) with Portuguese chat pairs (data/chat_train.txt, repeated so
they are ~15% of the corpus) and keeps training with a small learning rate.

Progress is saved every 100 steps in model/train_state.pt, so the run can be
resumed if it is stopped. The best model is saved to
model/matheus-gpt-6.3-astra-opus.pt.

Run: .venv/bin/python train_more.py
"""
import json
import math
import time
from pathlib import Path

import torch

from model import Config, GPT

torch.manual_seed(2026)
torch.set_num_threads(2)

DATA = Path("data")
OUT = Path("model")
CKPT = OUT / "matheus-gpt-6.3-astra-opus.pt"
BASE_CKPT = OUT / "backup-code-only.pt"
STATE = OUT / "train_state.pt"
CHAT_SHARE = 0.15
TOTAL_STEPS = 3500
BATCH = 24
LR = 1.5e-3
WARMUP = 100
EVAL_EVERY = 250
STATE_EVERY = 100
EVAL_ITERS = 16
CLIP = 1.0

base = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
chars = base["chars"]
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
BASE_STEP = base.get("step", 0) + 1

code_train = (DATA / "train.txt").read_text(encoding="utf-8")
code_val = (DATA / "val.txt").read_text(encoding="utf-8")
chat_train = (DATA / "chat_train.txt").read_text(encoding="utf-8")
chat_val = (DATA / "chat_val.txt").read_text(encoding="utf-8")

# Repeat and spread chat blocks so chat is about CHAT_SHARE of the training text.
blocks = [b for b in chat_train.split("\n\n") if b.strip()]
repeats = max(1, round(CHAT_SHARE * len(code_train) / ((1 - CHAT_SHARE) * len(chat_train))))
gen = torch.Generator().manual_seed(99)
chat_blocks = []
for _ in range(repeats):
    perm = torch.randperm(len(blocks), generator=gen).tolist()
    chat_blocks.extend(blocks[i] for i in perm)

chunk_size = max(1, len(code_train) // 8)
code_chunks = [code_train[i:i + chunk_size] for i in range(0, len(code_train), chunk_size)]
per_chunk = max(1, len(chat_blocks) // max(1, len(code_chunks) - 1))
mixed_parts = []
pos = 0
for ch in code_chunks[:-1]:
    mixed_parts.append(ch)
    part = chat_blocks[pos:pos + per_chunk]
    pos += per_chunk
    if part:
        mixed_parts.append("\n\n" + "\n\n".join(part) + "\n\n")
mixed_parts.append(code_chunks[-1])
mixed_parts.append("\n\n" + "\n\n".join(chat_blocks[pos:]) + "\n\n")
train_text = "".join(mixed_parts)

train_t = torch.tensor(encode(train_text), dtype=torch.long)
code_val_t = torch.tensor(encode(code_val), dtype=torch.long)
chat_val_t = torch.tensor(encode(chat_val * 8), dtype=torch.long)

cfg = Config(**base["config"])
model = GPT(cfg)
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
gen = torch.Generator().manual_seed(1234)

start_step = 0
best_val = float("inf")
if STATE.exists():
    st = torch.load(STATE, map_location="cpu", weights_only=False)
    if st.get("total_steps") == TOTAL_STEPS and st.get("chat_share") == CHAT_SHARE:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_step = st["step"] + 1
        best_val = st["best_val"]
        print(f"resuming from step {start_step}", flush=True)
    else:
        model.load_state_dict(base["model"])
else:
    model.load_state_dict(base["model"])

chat_tokens = sum(len(encode(b)) for b in chat_blocks)
print(f"params={n_params:,} code={len(code_train):,} chat_repeats={repeats} "
      f"chat_tokens={chat_tokens:,} train_tokens={len(train_t):,} "
      f"chat_share={chat_tokens / len(train_t):.1%}", flush=True)


def get_batch(t, g):
    ix = torch.randint(len(t) - cfg.block_size - 1, (BATCH,), generator=g)
    x = torch.stack([t[i:i + cfg.block_size] for i in ix])
    y = torch.stack([t[i + 1:i + 1 + cfg.block_size] for i in ix])
    return x, y


@torch.no_grad()
def loss_on(t):
    model.eval()
    losses = torch.zeros(EVAL_ITERS)
    for i in range(EVAL_ITERS):
        x, y = get_batch(t, gen)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    ratio = (step - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(ratio, 1.0))))


def save_model(step, val_loss):
    torch.save({
        "model": model.state_dict(),
        "config": vars(cfg),
        "chars": chars,
        "step": BASE_STEP + step,
        "val_loss": val_loss,
    }, CKPT)


def save_state(step, val_loss):
    tmp = STATE.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "best_val": best_val,
        "total_steps": TOTAL_STEPS,
        "chat_share": CHAT_SHARE,
        "val_loss": val_loss,
    }, tmp)
    tmp.replace(STATE)


t0 = time.time()
last_val = None
model.train()
for step in range(start_step, TOTAL_STEPS):
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = get_batch(train_t, gen)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    opt.step()

    if step % 50 == 0:
        print(f"step {step:5d}/{TOTAL_STEPS} | lr {lr:.5f} | train loss {loss.item():.4f} | {time.time() - t0:6.1f}s", flush=True)

    if step % EVAL_EVERY == 0 or step == TOTAL_STEPS - 1:
        cv, hv = loss_on(code_val_t), loss_on(chat_val_t)
        val = (cv + hv) / 2
        last_val = val
        marker = ""
        if val < best_val:
            best_val = val
            save_model(step, best_val)
            marker = " *saved*"
        print(f"[eval] step {step:5d} | code {cv:.4f} | chat {hv:.4f} | mean {val:.4f}{marker}", flush=True)

    if step % STATE_EVERY == 0:
        save_state(step, last_val if last_val is not None else float("inf"))

# final state
last = TOTAL_STEPS - 1
save_state(last, last_val if last_val is not None else float("inf"))
torch.save({
    "model": model.state_dict(),
    "config": vars(cfg),
    "chars": chars,
    "step": BASE_STEP + last,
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
    "steps": BASE_STEP + TOTAL_STEPS,
    "batch_size": BATCH,
    "val_loss": best_val,
    "top1_accuracy_estimate": math.exp(-best_val),
    "training_data": "CPython 3.12 standard library source code (PSF license, open source) + Portuguese conversation pairs written for this project",
    "chat_pairs": len(blocks),
    "chat_share": round(chat_tokens / len(train_t), 3),
    "train_chars": len(train_t),
    "val_chars": len(code_val_t) + len(chat_val_t),
    "train_seconds": round(time.time() - t0, 1),
}
(OUT / "model_card.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("DONE", json.dumps(meta, ensure_ascii=False), flush=True)
