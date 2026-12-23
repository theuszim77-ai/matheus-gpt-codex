"""Web server for Matheus GPT 6.3 Astra Opus.

Serves the site and an API that runs the locally trained model.
Run: .venv/bin/python server.py   (PORT env var, default 3000)
"""
import json
import os
import threading
import time
import unicodedata
from difflib import SequenceMatcher
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import biblioteca
import llm

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
CKPT = ROOT / "model" / "matheus-gpt-6.3-astra-opus.pt"
CHAT_CKPT = ROOT / "model" / "matheus-chat.pt"
CARD = ROOT / "model" / "model_card.json"
TEACH_FILE = ROOT / "data" / "user_qa.txt"

def _port_env():
    try:
        p = int(os.environ.get("PORT", "3000") or 3000)
    except ValueError:
        return 3000
    return p if 0 < p < 65536 else 3000


PORT = _port_env()
# Teto de tokens por resposta (o Render free usa um valor menor para responder mais rapido).
try:
    MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "160") or 160)
except ValueError:
    MAX_NEW_TOKENS = 160
MAX_NEW_TOKENS = max(16, min(MAX_NEW_TOKENS, 800))

_lock = threading.Lock()
_state = {}


def load_model(kind="code"):
    import torch
    from model import Config, GPT
    if kind == "chat" and CHAT_CKPT.exists():
        mtime = CHAT_CKPT.stat().st_mtime_ns
        cur = _state.get("chat")
        if cur is not None and cur.get("mtime") == mtime:
            return cur
        ckpt = torch.load(CHAT_CKPT, map_location="cpu", weights_only=False)
        cfg = Config(**ckpt["config"])
        model = GPT(cfg)
        model.load_state_dict(ckpt["model"])
        model.eval()
        st = {
            "model": model,
            "cfg": cfg,
            "chars": ckpt["chars"],
            "stoi": {c: i for i, c in enumerate(ckpt["chars"])},
            "itos": {i: c for i, c in enumerate(ckpt["chars"])},
            "mtime": mtime,
            "step": ckpt.get("step"),
            "val_loss": ckpt.get("val_loss"),
        }
        _state["chat"] = st
        return st
    if kind in _state:
        return _state[kind]
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    st = {
        "model": model,
        "cfg": cfg,
        "chars": ckpt["chars"],
        "stoi": {c: i for i, c in enumerate(ckpt["chars"])},
        "itos": {i: c for i, c in enumerate(ckpt["chars"])},
    }
    _state[kind] = st
    return st


CODE_START = ("def ", "class ", "import ", "from ", "async ", "for ", "while ",
              "if ", "elif ", "else", "try", "with ", "return ", "#", "@")


def looks_like_code(text):
    s = text.strip()
    if not s:
        return False
    if s.startswith(CODE_START):
        return True
    if s.endswith(("(", ":", "{", "[", "=", ",")):
        return True
    lines = s.splitlines()
    if len(lines) > 1 and any(l.startswith((" ", "\t")) for l in lines[1:]):
        return True
    return False


def build_chat_prompt(prompt):
    p = prompt.strip()
    if "Usuário:" not in p and "Matheus:" not in p:
        p = "Usuário: " + p
    if not p.endswith("Matheus:"):
        p = p + "\nMatheus:"
    lines = p.split("\n")
    while len("\n".join(lines)) > 128 and len(lines) > 2:
        lines.pop(0)
    return "\n".join(lines)[-128:]


def parse_taught():
    pairs = []
    for b in read_taught():
        lines = b.split("\n")
        if len(lines) < 2 or not lines[0].startswith("Usuário:"):
            continue
        q = lines[0][len("Usuário:"):].strip()
        rest = "\n".join(lines[1:])
        a = rest.split("Matheus:", 1)[-1].strip()
        if q and a:
            pairs.append((q, a))
    return pairs


IDENTITY_ANSWER = "Sou o Matheus GPT 6.3 Astra Opus, criado pelo Matheus Medeiros de Andrade. 😎"
IDENTITY_QUESTIONS = {
    "quem e vc", "quem e voce", "quem e tu", "qual e o seu nome", "qual seu nome",
    "qual o seu nome", "quem te criou", "quem criou voce", "quem criou vc",
    "qual modelo voce usa", "qual o seu modelo", "voce e o qwen", "voce e o chatgpt",
    "voce e o openai", "voce e o matheus gpt",
}


def norm_question(text):
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = "".join(c if c.isalnum() else " " for c in s)
    return " ".join(s.split())


def taught_exact_answer(text, pairs):
    """Resposta ensinada quando a pergunta é igual a uma pergunta ensinada."""
    key = norm_question(text)
    if not key:
        return None
    for q, a in reversed(pairs):
        if norm_question(q) == key:
            return a
    return None


def taught_similar_answer(text, pairs, limiar=0.86):
    """Resposta ensinada quando a pergunta é bem parecida com uma ensinada."""
    key = norm_question(text)
    if len(key) < 4 or len(pairs) == 0:
        return None
    melhor, nota = None, limiar
    for q, a in pairs:
        kq = norm_question(q)
        if not kq:
            continue
        nota_q = SequenceMatcher(None, key, kq).ratio()
        if nota_q >= nota:
            melhor, nota = a, nota_q
    return melhor


def extract_question(prompt):
    text = prompt.strip()
    if "Usuário:" in text:
        parts = [p for p in text.split("Usuário:") if p.strip()]
        if parts:
            text = parts[-1].split("\nMatheus:")[0].strip()
    return text


def is_identity_question(key):
    return key in IDENTITY_QUESTIONS or key.startswith(("quem e vc", "quem e voce", "quem te criou", "quem criou voce"))


def build_llm_messages(text, pairs, history, contexto=""):
    system = llm.SYSTEM_PROMPT
    if contexto:
        system += (
            "\n\nInformações buscadas agora na internet e nos livros da sua biblioteca "
            "(use quando ajudar a responder; ignore se não tiver relação com a pergunta):\n"
            + contexto
        )
    messages = [{"role": "system", "content": system}]
    for q, a in pairs[-4:]:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    if history:
        for m in history[-4:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip():
                messages.append({"role": m["role"], "content": str(m["content"])[:600]})
    messages.append({"role": "user", "content": text})
    return messages


def chat_with_llm(prompt, max_tokens=120, temperature=0.7, history=None):
    text = extract_question(prompt)
    key = norm_question(text)
    if is_identity_question(key):
        return IDENTITY_ANSWER
    pairs = parse_taught()
    exact = taught_exact_answer(text, pairs) or taught_similar_answer(text, pairs)
    if exact:
        return exact
    limit = max(16, min(int(max_tokens), MAX_NEW_TOKENS))
    contexto = biblioteca.contexto(text)
    messages = build_llm_messages(text, pairs, history, contexto)
    return llm.chat(messages, max_new_tokens=limit, temperature=float(temperature))


def stream_chat_with_llm(prompt, max_tokens=120, temperature=0.7, history=None):
    """Gera a resposta em pedaços, para o site mostrar o texto aparecendo."""
    text = extract_question(prompt)
    key = norm_question(text)
    if is_identity_question(key):
        yield IDENTITY_ANSWER
        return
    pairs = parse_taught()
    exact = taught_exact_answer(text, pairs) or taught_similar_answer(text, pairs)
    if exact:
        yield exact
        return
    limit = max(16, min(int(max_tokens), MAX_NEW_TOKENS))
    contexto = biblioteca.contexto(text)
    messages = build_llm_messages(text, pairs, history, contexto)
    yield from llm.chat_stream(messages, max_new_tokens=limit, temperature=float(temperature))


def generate(prompt, max_tokens=140, temperature=0.8, top_k=40, mode="auto", history=None):
    if mode == "chat":
        chat = True
    elif mode == "code":
        chat = False
    else:
        has_labels = "Usuário:" in prompt or "Matheus:" in prompt
        chat = has_labels or not looks_like_code(prompt)
    if chat and llm.available():
        with _lock:
            return chat_with_llm(prompt, max_tokens, temperature, history)
    with _lock:
        import torch
        st = load_model("chat" if chat else "code")
        stoi, itos = st["stoi"], st["itos"]
        model, cfg = st["model"], st["cfg"]
        if chat:
            prompt = build_chat_prompt(prompt)
            max_tokens = min(int(max_tokens), 160)
            temperature = min(float(temperature), 0.5)
        ids = [stoi[c] for c in prompt if c in stoi]
        if not ids:
            ids = [stoi.get("\n", 0)]
        ids = ids[-cfg.block_size:]
        x = torch.tensor([ids], dtype=torch.long)
        max_tokens = max(1, min(int(max_tokens), 800))
        temperature = max(0.05, min(float(temperature), 2.0))
        stop_ids = {stoi["\n"]} if chat and "\n" in stoi else None
        out = model.generate(x, max_new_tokens=max_tokens, temperature=temperature,
                             top_k=int(top_k), stop_ids=stop_ids)
        text = "".join(itos[i] for i in out[0].tolist()[len(ids):])
        return text


def read_taught():
    if not TEACH_FILE.exists():
        return []
    return [b for b in TEACH_FILE.read_text(encoding="utf-8").split("\n\n") if b.strip()]


def teach(question, answer):
    """Save a Q&A pair. The base LLM uses the pairs as examples in every chat."""
    with _lock:
        q = " ".join(str(question).split())
        a = " ".join(str(answer).split())
        if not llm.available():
            st = load_model("chat")
            known = set(st["stoi"])
            q = "".join(c for c in q if c in known).strip()
            a = "".join(c for c in a if c in known).strip()
        if not q or not a:
            raise ValueError("Pergunta ou resposta vazia.")
        if len(q) > 200 or len(a) > 400:
            raise ValueError("Pergunta ou resposta longa demais. Use até 200 e 400 caracteres.")
        block = f"Usuário: {q}\nMatheus: {a}"
        if llm.available():
            blocks = [b for b in read_taught() if b.split("\n")[0].strip().lower() != f"usuário: {q}".lower()]
            blocks.append(block)
            tmp = TEACH_FILE.with_suffix(".tmp")
            tmp.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
            tmp.replace(TEACH_FILE)
            return len(blocks), block
        st = load_model("chat")
        stoi, itos = st["stoi"], st["itos"]
        known = set(stoi)
        blocks = [b for b in read_taught() if b.split("\n")[0].strip().lower() != f"usuário: {q}".lower()]
        blocks.append(block)
        tmp = TEACH_FILE.with_suffix(".tmp")
        tmp.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
        tmp.replace(TEACH_FILE)

        # Quick fine-tune on the taught pairs (a few seconds).
        import torch
        model, cfg = st["model"], st["cfg"]
        text = ("\n\n".join(blocks) + "\n\n") * 16
        ids = [stoi[c] for c in text if c in stoi]
        t = torch.tensor(ids, dtype=torch.long)
        if len(t) > cfg.block_size + 1:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
            gen = torch.Generator().manual_seed(int(time.time()))
            steps = 24 + 8 * len(blocks)
            model.train()
            for _ in range(steps):
                if len(t) - cfg.block_size - 1 <= 0:
                    break
                ix = torch.randint(len(t) - cfg.block_size - 1, (8,), generator=gen)
                x = torch.stack([t[i:i + cfg.block_size] for i in ix])
                y = torch.stack([t[i + 1:i + 1 + cfg.block_size] for i in ix])
                _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            ck = {"model": model.state_dict(), "config": vars(cfg), "chars": st["chars"], "step": -1, "val_loss": None}
            ctmp = CHAT_CKPT.with_suffix(".tmp")
            torch.save(ck, ctmp)
            ctmp.replace(CHAT_CKPT)
            st["mtime"] = CHAT_CKPT.stat().st_mtime_ns
        return len(blocks), block


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/model":
            if CARD.exists():
                return self._json(200, json.loads(CARD.read_text(encoding="utf-8")))
            return self._json(404, {"error": "model card not found"})
        if path == "/api/teach":
            blocks = read_taught()
            return self._json(200, {"count": len(blocks), "pairs": blocks})
        if path == "/api/status":
            status = {}
            sf = ROOT / "model" / "train_status.json"
            if sf.exists():
                try:
                    status = json.loads(sf.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    status = {}
            blocks = read_taught()
            info = {
                "training": status,
                "taught_count": len(blocks),
                "taught": blocks[-8:],
                "engine": "Matheus GPT 6.3 Astra Opus" if llm.available() else "modelo próprio pequeno",
                "backend": llm.engine() if llm.available() else "modelo próprio pequeno",
                "llm_loaded": bool(llm._state),
                "chat_loaded": "chat" in _state,
                "internet": True,
                "books": biblioteca.contar_livros(),
            }
            if "chat" in _state:
                info["chat_step"] = _state["chat"].get("step")
                info["vocab"] = len(_state["chat"]["chars"])
            return self._json(200, info)
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/generate", "/api/teach", "/api/stream"):
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 100_000:
            return self._json(413, {"error": "request too large"})
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
        if path == "/api/teach":
            try:
                count, block = teach(data.get("question", ""), data.get("answer", ""))
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, {"count": count, "pair": block})
        if path == "/api/stream":
            prompt = str(data.get("prompt", ""))
            started = time.time()
            mode = str(data.get("mode", "chat"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(obj):
                self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            try:
                if mode == "code" or not llm.available():
                    text = generate(
                        prompt,
                        max_tokens=data.get("max_tokens", 140),
                        temperature=data.get("temperature", 0.7),
                        mode=mode,
                        history=data.get("history"),
                    )
                    emit({"text": text})
                else:
                    with _lock:
                        for piece in stream_chat_with_llm(
                            prompt,
                            max_tokens=data.get("max_tokens", 140),
                            temperature=data.get("temperature", 0.7),
                            history=data.get("history"),
                        ):
                            emit({"delta": piece})
                emit({"done": True, "seconds": round(time.time() - started, 2)})
            except Exception as exc:  # keep the server up on bad input
                try:
                    emit({"error": str(exc)})
                except Exception:
                    pass
            return
        prompt = str(data.get("prompt", ""))
        try:
            text = generate(
                prompt,
                max_tokens=data.get("max_tokens", 140),
                temperature=data.get("temperature", 0.8),
                mode=str(data.get("mode", "auto")),
                history=data.get("history"),
            )
        except Exception as exc:  # keep the server up on bad input
            return self._json(500, {"error": str(exc)})
        return self._json(200, {"text": text})


if __name__ == "__main__":
    print(f"Matheus GPT 6.3 Astra Opus em http://0.0.0.0:{PORT}", flush=True)
    if llm.available():
        # Deixa o motor carregado antes da primeira pergunta.
        threading.Thread(target=llm.load, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
