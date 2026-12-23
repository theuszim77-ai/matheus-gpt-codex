"""Fine-tune a chat version of Matheus GPT 6.3 Astra Opus.

Starts from the code-only checkpoint (model/backup-code-only.pt) and trains
mostly on Portuguese conversation pairs (data/chat_train.txt), with a small
share of code so the model does not forget language patterns.

Saves the best chat model to model/matheus-chat.pt.
Progress is saved every 100 steps in model/chat_state.pt, so it can resume.

Run: .venv/bin/python train_chat.py
"""
import json
import math
import time
from pathlib import Path

import torch

from model import Config, GPT

torch.manual_seed(4242)
torch.set_num_threads(2)

DATA = Path("data")
OUT = Path("model")
CHAT_CKPT = OUT / "matheus-chat.pt"
STATE = OUT / "chat_state.pt"
BASE_CKPT = OUT / "backup-code-only.pt"
CARD = OUT / "model_card.json"
CHAT_SHARE = 0.85
TARGET_CHARS = 6_000_000
TOTAL_STEPS = 2400
BATCH = 24
LR = 1.2e-3
WARMUP = 100
EVAL_EVERY = 200
STATE_EVERY = 50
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

USER_QA = DATA / "user_qa.txt"
user_qa = USER_QA.read_text(encoding="utf-8") if USER_QA.exists() else ""
user_blocks = [b for b in user_qa.split("\n\n") if b.strip()]
blocks = [b for b in chat_train.split("\n\n") if b.strip()]
repeats = max(1, round(TARGET_CHARS * CHAT_SHARE / len(chat_train)))
gen = torch.Generator().manual_seed(77)
chat_blocks = []
for _ in range(repeats):
    perm = torch.randperm(len(blocks), generator=gen).tolist()
    chat_blocks.extend(blocks[i] for i in perm)
    chat_blocks.extend(user_blocks)
print(f"user_taught_pairs={len(user_blocks)}", flush=True)

# Small code pieces spread through the chat blocks.
code_target = int(len(chat_train) * repeats * (1 - CHAT_SHARE) / CHAT_SHARE)
code_pieces = []
pos = 0
while pos < min(code_target, len(code_train)):
    piece = code_train[pos:pos + 1200]
    code_pieces.append(piece)
    pos += 1200
per_chunk = max(1, len(chat_blocks) // max(1, len(code_pieces)))
mixed = []
ci = 0
for i in range(0, len(chat_blocks), per_chunk):
    mixed.append("\n\n".join(chat_blocks[i:i + per_chunk]) + "\n\n")
    if ci < len(code_pieces):
        mixed.append(code_pieces[ci] + "\n\n")
        ci += 1
train_text = "".join(mixed)

train_t = torch.tensor(encode(train_text), dtype=torch.long)
chat_val_t = torch.tensor(encode(chat_val * 8), dtype=torch.long)
code_val_t = torch.tensor(encode(code_val), dtype=torch.long)

cfg = Config(**base["config"])
model = GPT(cfg)
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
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

chat_tokens = len(chat_train) * repeats
print(f"params={n_params:,} chat_repeats={repeats} chat_share={chat_tokens / len(train_t):.1%} "
      f"train_tokens={len(train_t):,}", flush=True)


def get_batch(t, g):
    ix = torch.randint(len(t) - cfg.block_size - 1, (BATCH,), generator=g)
    x = torch.stack([t[i:i + cfg.block_size] for i in ix])
    y = torch.stack([t[i + 1:i + 1 + cfg.block_size] for i in ix])
    return x, y


@torch.no_grad()
def loss_on(t, iters=EVAL_ITERS):
    model.eval()
    losses = torch.zeros(iters)
    for i in range(iters):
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
    }, CHAT_CKPT)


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
        hv, cv = loss_on(chat_val_t), loss_on(code_val_t, 8)
        last_val = hv
        best_val = hv
        save_model(step, hv)
        print(f"[eval] step {step:5d} | chat {hv:.4f} | code {cv:.4f} *saved*", flush=True)

    if step % STATE_EVERY == 0:
        save_state(step, last_val if last_val is not None else float("inf"))

last = TOTAL_STEPS - 1
save_state(last, last_val if last_val is not None else float("inf"))

meta = json.loads(CARD.read_text(encoding="utf-8")) if CARD.exists() else {}
meta.update({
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
    "val_loss": base.get("val_loss"),
    "top1_accuracy_estimate": math.exp(-(base.get("val_loss") or 1.0)),
    "chat_model": "model/matheus-chat.pt",
    "chat_val_loss": best_val,
    "top1_accuracy_chat_estimate": math.exp(-best_val),
    "training_data": "CPython 3.12 standard library source code (PSF license, open source) + Portuguese conversation pairs written for this project",
    "chat_pairs": len(blocks),
    "chat_share": CHAT_SHARE,
    "train_chars": len(train_t),
    "val_chars": len(code_val_t),
})
CARD.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("DONE", json.dumps(meta, ensure_ascii=False), flush=True)
