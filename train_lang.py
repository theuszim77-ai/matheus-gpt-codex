"""Train the chat model on Portuguese prose (public-domain books) plus the
chat pairs and a bit of code.

Starts from model/backup-code-only.pt, extends the character vocabulary when
new characters appear, and saves the running model to model/matheus-chat.pt.
Progress is saved every 50 steps in model/lang_state.pt, so it can resume.

Run: .venv/bin/python train_lang.py   (use `timeout 255` for blocks)
"""
import json
import math
import time
from pathlib import Path

import torch

from model import Config, GPT

torch.manual_seed(9090)
torch.set_num_threads(2)

DATA = Path("data")
OUT = Path("model")
CHAT_CKPT = OUT / "matheus-chat.pt"
STATE = OUT / "lang_state.pt"
BASE_CKPT = OUT / "backup-code-only.pt"
CARD = OUT / "model_card.json"

TOTAL_STEPS = 3000
BATCH = 24
LR = 2e-3
WARMUP = 100
EVAL_EVERY = 200
STATE_EVERY = 50
EVAL_ITERS = 12
CLIP = 1.0

BOOKS_SHARE = 0.50   # prose + word list + dictionary
CHAT_SHARE = 0.28
CODE_SHARE = 0.12
TARGET_CHARS = 7_000_000  # books side is capped by the corpus size

base = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
old_chars = base["chars"]
books_train = (DATA / "books_train.txt").read_text(encoding="utf-8")
books_val = (DATA / "books_val.txt").read_text(encoding="utf-8")
chat_train = (DATA / "chat_train.txt").read_text(encoding="utf-8")
chat_val = (DATA / "chat_val.txt").read_text(encoding="utf-8")
code_train = (DATA / "train.txt").read_text(encoding="utf-8")
code_val = (DATA / "val.txt").read_text(encoding="utf-8")
user_qa = (DATA / "user_qa.txt").read_text(encoding="utf-8") if (DATA / "user_qa.txt").exists() else ""

all_text = books_train + books_val + chat_train + chat_val + code_train[:200000] + code_val + user_qa
chars = "".join(sorted(set(old_chars) | set(all_text)))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
EXTRA = len(chars) - len(old_chars)

# --- build the mixed corpus -------------------------------------------------
blocks = [b for b in chat_train.split("\n\n") if b.strip()]
user_blocks = [b for b in user_qa.split("\n\n") if b.strip()]


def repeat_to(text_blocks, target_chars, seed, extra=()):
    n = sum(len(b) + 2 for b in text_blocks)
    reps = max(1, round(target_chars / n))
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(reps):
        perm = torch.randperm(len(text_blocks), generator=g).tolist()
        for i in perm:
            out.append(text_blocks[i])
        out.extend(extra)
    return out


# chat side: as many tokens as CHAT_SHARE of target
chat_blocks = repeat_to(blocks, TARGET_CHARS * CHAT_SHARE, 55, user_blocks)
chat_text = "\n\n".join(chat_blocks) + "\n\n"
chat_chars = len(chat_text)

# code side: small pieces spread around
code_target = int(TARGET_CHARS * CODE_SHARE)
code_pieces = []
pos = 0
while pos < min(code_target, len(code_train)):
    code_pieces.append(code_train[pos:pos + 1200])
    pos += 1200

# books side: cut the prose/word text into chunks
books_target = int(TARGET_CHARS * BOOKS_SHARE)
books_cut = books_train[:books_target]
bchunk = 1600
book_pieces = [books_cut[i:i + bchunk] for i in range(0, len(books_cut), bchunk)]

# interleave: books, then some chat, then code, repeated
parts = []
n_groups = max(1, len(book_pieces) // max(1, (len(chat_blocks) // 6 or 1)))
ci = 0
cbi = 0
CHAT_GROUP = 6
CODE_EVERY = 8
gcount = 0
for bp in book_pieces:
    parts.append(bp + "\n\n")
    gcount += 1
    if gcount % 2 == 0 and ci < len(chat_blocks):
        parts.append("\n\n".join(chat_blocks[ci:ci + CHAT_GROUP]) + "\n\n")
        ci += CHAT_GROUP
    if gcount % CODE_EVERY == 0 and cbi < len(code_pieces):
        parts.append(code_pieces[cbi] + "\n\n")
        cbi += 1
if ci < len(chat_blocks):
    parts.append("\n\n".join(chat_blocks[ci:]) + "\n\n")
if cbi < len(code_pieces):
    parts.append("\n\n".join(code_pieces[cbi:]) + "\n\n")
train_text = "".join(parts)

train_t = torch.tensor(encode(train_text), dtype=torch.long)
books_val_t = torch.tensor(encode(books_val), dtype=torch.long)
chat_val_t = torch.tensor(encode(chat_val * 8), dtype=torch.long)

print(f"extra_chars={EXTRA} vocab={len(chars)} train_tokens={len(train_t):,} "
      f"books={len(books_cut):,} chat={chat_chars:,} code={sum(len(p) for p in code_pieces):,}", flush=True)

# --- model with extended vocabulary ----------------------------------------
cfg = Config(vocab_size=len(chars), n_layer=base["config"]["n_layer"], n_head=base["config"]["n_head"],
             n_embd=base["config"]["n_embd"], block_size=base["config"]["block_size"],
             dropout=base["config"]["dropout"])
model = GPT(cfg)
n_params = sum(p.numel() for p in model.parameters())
with torch.no_grad():
    sd = model.state_dict()
    bsd = base["model"]
    if EXTRA == 0:
        for k in sd:
            if k in bsd:
                sd[k].copy_(bsd[k])
    else:
        sd["tok_emb.weight"][: len(old_chars)].copy_(bsd["tok_emb.weight"])
        sd["head.weight"][: len(old_chars)].copy_(bsd["head.weight"])
        for k in sd:
            if k in bsd and k not in ("tok_emb.weight", "head.weight"):
                sd[k].copy_(bsd[k])
        # small random init for new rows
        g = torch.Generator().manual_seed(11)
        sd["tok_emb.weight"][len(old_chars):].normal_(0, 0.02, generator=g)

opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
gen = torch.Generator().manual_seed(1234)

start_step = 0
if STATE.exists():
    st = torch.load(STATE, map_location="cpu", weights_only=False)
    if st.get("total_steps") == TOTAL_STEPS and st.get("vocab") == len(chars):
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_step = st["step"] + 1
        print(f"resuming from step {start_step}", flush=True)
    else:
        print("state from another run, starting fresh", flush=True)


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


def save_model(step, books_l, chat_l):
    tmp = CHAT_CKPT.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "config": vars(cfg),
        "chars": chars,
        "step": step,
        "val_loss": chat_l,
        "books_loss": books_l,
    }, tmp)
    tmp.replace(CHAT_CKPT)


def write_status(step, train_loss=None, books_l=None, chat_l=None, done=False):
    sf = OUT / "train_status.json"
    data = {
        "stage": "Livros, dicionário, conversa e código",
        "step": step,
        "total": TOTAL_STEPS,
        "percent": round(100 * (step + 1) / TOTAL_STEPS, 1),
        "train_loss": train_loss,
        "books_loss": books_l,
        "chat_loss": chat_l,
        "vocab": len(chars),
        "done": done,
        "updated": time.time(),
    }
    tmp = sf.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sf)


def save_state(step):
    tmp = STATE.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "total_steps": TOTAL_STEPS,
        "vocab": len(chars),
    }, tmp)
    tmp.replace(STATE)


t0 = time.time()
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
        write_status(step, train_loss=round(loss.item(), 4))

    if step % EVAL_EVERY == 0 or step == TOTAL_STEPS - 1:
        bl, cl = loss_on(books_val_t), loss_on(chat_val_t)
        save_model(step, bl, cl)
        write_status(step, train_loss=round(loss.item(), 4), books_l=round(bl, 4), chat_l=round(cl, 4))
        print(f"[eval] step {step:5d} | books {bl:.4f} | chat {cl:.4f} *saved*", flush=True)

    if step % STATE_EVERY == 0:
        save_state(step)

save_state(TOTAL_STEPS - 1)
write_status(TOTAL_STEPS - 1, done=True)

meta = json.loads(CARD.read_text(encoding="utf-8")) if CARD.exists() else {}
meta.update({
    "chat_model": "model/matheus-chat.pt",
    "chat_vocab_size": len(chars),
    "lang_steps": TOTAL_STEPS,
    "training_data": (
        "CPython 3.12 standard library source code (PSF license, open source); "
        "public-domain Portuguese books from Project Gutenberg (Machado de Assis, Eça de Queirós, "
        "Aluísio Azevedo, Camilo Castelo Branco, A Cidade e as Serras, Contos, and others); "
        "Novo dicionário da língua portuguesa (Cândido de Figueiredo, public domain); "
        "pt_BR word list from LibreOffice dictionaries; Portuguese conversation pairs written for this project"
    ),
    "chat_share": CHAT_SHARE,
    "books_share": BOOKS_SHARE,
    "code_share": CODE_SHARE,
})
CARD.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("DONE", flush=True)
