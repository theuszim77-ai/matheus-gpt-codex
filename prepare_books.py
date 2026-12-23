"""Prepare Portuguese language corpus from public-domain books (Project
Gutenberg) and the open pt_BR word list (LibreOffice dictionaries).

Writes data/books_train.txt, data/books_val.txt and data/books_chars.txt.
"""
import random
import re
from pathlib import Path

DATA = Path("data")
BOOKS = DATA / "books"


def read_text(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="ignore")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    def cut(start_marker, end_marker):
        nonlocal text
        i = text.find(start_marker)
        if i != -1:
            text = text[i + len(start_marker):]
        j = text.find(end_marker)
        if j != -1:
            text = text[:j]

    cut("*** START OF THE PROJECT GUTENBERG EBOOK", "*** END OF THE PROJECT GUTENBERG EBOOK")
    cut("*** START OF THIS PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK")
    return text


def clean(text):
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


random.seed(7)
books = []
for p in sorted(BOOKS.glob("*.txt")):
    t = clean(read_text(p))
    if len(t) > 10000:
        books.append((p.stem, t))
        print(f"book {p.stem}: {len(t):,} chars | {t[:60]!r}")

# Word list: hunspell file, first line is the count, entries look like "casa/S"
word_list = []
dic = BOOKS / "pt_BR.dic"
if dic.exists():
    lines = read_text(dic).split("\n")[1:]
    words = []
    for line in lines:
        w = line.split("/")[0].strip()
        if w and re.fullmatch(r"[A-Za-zÀ-ÿ]+", w):
            words.append(w.lower())
    words = sorted(set(words))
    random.shuffle(words)
    word_list = words
    print(f"words pt_BR: {len(words):,}")

random.shuffle(books)
train_books, val_books = [], []
total = 0
for i, (name, t) in enumerate(books):
    if i % 5 == 0 and len(val_books) < 2:
        val_books.append(t)
    else:
        train_books.append(t)

# Keep prose within 5.2M chars, dictionary words within 1.0M chars.
prose = []
size = 0
for t in train_books:
    if size >= 5_200_000:
        break
    piece = t[: 5_200_000 - size]
    prose.append(piece)
    size += len(piece)
prose_text = "\n\n".join(prose)

word_text = ""
if word_list:
    acc = []
    n = 0
    for w in word_list:
        acc.append(w)
        n += len(w) + 1
        if n >= 900_000:
            break
    word_text = "\n".join(acc)
# Also a slice of the old Portuguese dictionary (Figueiredo) for definitions.
for p in sorted(BOOKS.glob("*.txt")):
    first = clean(read_text(p))[:120]
    if "dicion" in first.lower() or "dicion" in p.read_text(encoding="utf-8", errors="ignore")[:2000].lower():
        d_txt = clean(read_text(p))
        word_text = word_text + "\n\n" + d_txt[: 500_000]
        print(f"dictionary text from {p.name}: {len(d_txt):,} chars")
        break

train_text = prose_text + "\n\n" + word_text
val_text = "\n\n".join(val_books)[:300_000]
(DATA / "books_train.txt").write_text(train_text, encoding="utf-8")
(DATA / "books_val.txt").write_text(val_text, encoding="utf-8")
chars = sorted(set(train_text + val_text))
(DATA / "books_chars.txt").write_text("".join(chars), encoding="utf-8")
print(f"books_train={len(train_text):,} books_val={len(val_text):,} vocab={len(chars)}")
