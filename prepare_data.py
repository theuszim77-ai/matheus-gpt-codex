"""Collect open Python source code (CPython standard library, PSF license)
into a train/val text corpus for the tiny char-level model."""
import os
import random
from pathlib import Path

ROOT = Path("/usr/lib/python3.12")
OUT = Path("data")
SKIP_PARTS = {"test", "tests", "idlelib", "lib2to3", "site-packages", "venv", "__pycache__", "turtledemo"}
MAX_BYTES = 8_000_000

random.seed(42)
files = []
for p in sorted(ROOT.rglob("*.py")):
    rel = p.relative_to(ROOT)
    if any(part in SKIP_PARTS for part in rel.parts):
        continue
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if len(text) < 200:
        continue
    files.append((str(rel), text))

random.shuffle(files)
total = 0
train_chunks, val_chunks = [], []
for i, (name, text) in enumerate(files):
    if i % 25 == 0:
        val_chunks.append(text)
    else:
        train_chunks.append(text)
    total += len(text)
    if total >= MAX_BYTES:
        break

OUT.mkdir(exist_ok=True)
train_text = "\n\n".join(train_chunks)
val_text = "\n\n".join(val_chunks)
(OUT / "train.txt").write_text(train_text, encoding="utf-8")
(OUT / "val.txt").write_text(val_text, encoding="utf-8")
(OUT / "sources.txt").write_text("\n".join(n for n, _ in files[:i + 1]), encoding="utf-8")
chars = sorted(set(train_text + val_text))
(OUT / "chars.txt").write_text("".join(chars), encoding="utf-8")
print(f"files={i + 1} train={len(train_text):,} chars val={len(val_text):,} chars vocab={len(chars)}")
