"""Web server for Matheus GPT 6.3 Astra Opus.

Serves the site and an API that runs the locally trained model.
Run: .venv/bin/python server.py   (PORT env var, default 3000)
"""
import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
from difflib import SequenceMatcher
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import biblioteca
import core
import estudo
import llm
import memory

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

# Tempo maximo total para responder (segundos). Depois disso, resposta rapida.
try:
    RESPONSE_SECONDS = float(os.environ.get("RESPONSE_SECONDS", "9") or 9)
except ValueError:
    RESPONSE_SECONDS = 9.0
RESPONSE_SECONDS = max(3.0, min(RESPONSE_SECONDS, 60.0))

# No plano Free (0,1 CPU) o modelo não gera resposta aberta em 10 s. Com FAST_REPLY=1
# a resposta aberta usa a busca na internet/livros e o fallback, sem esperar o modelo.
FAST_REPLY = str(os.environ.get("FAST_REPLY", "1")).strip() not in ("0", "false", "False", "nao", "não")

# Modo genio (padrao no site): internet -> Qwen -> filtros. Tempo maior para o modelo.
try:
    GENIUS_SECONDS = float(os.environ.get("GENIUS_SECONDS", "45") or 45)
except ValueError:
    GENIUS_SECONDS = 45.0
GENIUS_SECONDS = max(8.0, min(GENIUS_SECONDS, 120.0))
try:
    GENIUS_MAX_TOKENS = int(os.environ.get("GENIUS_MAX_TOKENS", "120") or 120)
except ValueError:
    GENIUS_MAX_TOKENS = 120
GENIUS_MAX_TOKENS = max(32, min(GENIUS_MAX_TOKENS, 160))
try:
    ESTUDO_INTERVALO = float(os.environ.get("STUDY_INTERVAL", "40") or 40)
except ValueError:
    ESTUDO_INTERVALO = 40.0
ESTUDO_INTERVALO = max(10.0, min(ESTUDO_INTERVALO, 600.0))
try:
    SYNC_INTERVALO = float(os.environ.get("SYNC_INTERVAL", "300") or 300)
except ValueError:
    SYNC_INTERVALO = 300.0
SYNC_INTERVALO = max(30.0, min(SYNC_INTERVALO, 3600.0))

FAST_FALLBACK = "Não achei isso na busca rápida. Tenta no modo gênio ou me ensina a resposta."
PC_BRIDGE_TOKEN = os.environ.get("PC_BRIDGE_TOKEN", "").strip()

_pc_lock = threading.Lock()
_pc_pending = []
_pc_results = {}
_pc_events = {}


def _pc_enviar(action, prompt=""):
    """Envia uma acao para a ponte local do PC e espera o resultado (ate 8 s)."""
    if not PC_BRIDGE_TOKEN:
        return ("Não tenho conexão com o seu PC agora: configure a variável PC_BRIDGE_TOKEN "
                "no Render e rode 'python3 ponte_pc.py' no seu computador.")
    import uuid
    pid = uuid.uuid4().hex[:10]
    ev = threading.Event()
    with _pc_lock:
        _pc_pending.append({"id": pid, "action": action, "prompt": str(prompt)[:200]})
        _pc_events[pid] = ev
    ev.wait(8.0)
    with _pc_lock:
        res = _pc_results.pop(pid, None)
        _pc_events.pop(pid, None)
        _pc_pending[:] = [j for j in _pc_pending if j.get("id") != pid]
    if res:
        return res.get("message") or res.get("error") or "Feito no seu PC."
    return "Mandei o pedido pro seu PC, mas a ponte local não respondeu em 8 s. Confirma que a ponte_pc.py está rodando e tente de novo."


def _quick_answer(contexto):
    """Resposta rápida sem o modelo: usa o que a busca já achou, ou o fallback."""
    c = " ".join(str(contexto or "").split())
    for pref in (r"Resumo da Wikipédia \([^)]*\):\s*", r"Trecho de «[^»]*»:\s*"):
        c = re.sub(pref, "", c)
    if len(c) < 40:
        return FAST_FALLBACK
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+", c) if f.strip()]
    out = ""
    for f in frases:
        if out and len(out) + len(f) > 220:
            break
        out = (out + " " + f).strip()
        if len(out) >= 90:
            break
    if len(out) > 240:
        out = out[:240].rsplit(" ", 1)[0] + "..."
    return "Achei isso pra você: " + out if out else FAST_FALLBACK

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


_SAUDACAO = re.compile(
    r"^(?:oi+|ola+|e ai|eae|salve|bom dia|boa tarde|boa noite|tudo bem|tudo bom|beleza|blz|tudo certo)"
    r"(?: matheus)?(?: tudo bem| tudo bom| de boa| beleza| blz)?$"
)
SAUDACAO_ANSWER = "Oi, Matheus! Tudo certo por aqui. E contigo? 😄"


def taught_exact_answer(text, pairs):
    """Resposta ensinada quando a pergunta é igual a uma pergunta ensinada."""
    key = norm_question(text)
    if not key:
        return None
    for q, a in reversed(pairs):
        if norm_question(q) == key:
            return a
    return None


_STOPW = set(
    "que qual quais voce vc seu sua meu minha meus minhas de do da dos das e o a os as um uma "
    "para pra por sobre muito mais tem ser foi era eu me no na em ao aos com sem se ja nao sim "
    "isso isto esse essa este esta quem como onde quando porque ta tá tipo umas uns".split()
)


def _content_words(key):
    return {w for w in key.split() if len(w) >= 4 and w not in _STOPW}


def _same_meaning(a, b):
    """Evita casar perguntas que mudam a palavra principal (comida x cor, meu x seu)."""
    wa, wb = set(a.split()), set(b.split())
    for x, y in (("meu", "seu"), ("minha", "sua"), ("meus", "seus"), ("minhas", "suas"),
                 ("seu", "meu"), ("sua", "minha"), ("seus", "meus"), ("suas", "minhas")):
        if (x in wa and y in wb) or (y in wa and x in wb):
            return False
    ca, cb = _content_words(a), _content_words(b)
    if not ca or not cb:
        return True
    # Toda palavra importante da pergunta precisa aparecer (ou ter o mesmo começo) na ensinada.
    for w in ca:
        if not any(w == v or (len(w) >= 5 and (w.startswith(v[:5]) or v.startswith(w[:5]))) for v in cb):
            return False
    return True


def taught_similar_answer(text, pairs, limiar=0.88):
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
        if nota_q >= nota and _same_meaning(key, kq):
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


MEM_FILE = ROOT / "data" / "memoria.txt"

# Padrões de frases em que o usuário conta algo sobre si mesmo.
_FACT_PATTERNS = [
    ("nome", re.compile(r"\b(?:meu nome (?:é|e)|eu me chamo|me chamo)\s+([^.!?\n]{2,60})", re.I)),
    ("nao_gosto", re.compile(r"\b(?:eu\s+)?n[ãa]o gosto (?:muito )?de\s+([^.!?\n]{2,80})", re.I)),
    ("gosto", re.compile(r"\b(?:eu\s+)?gosto (?:muito )?de\s+([^.!?\n]{2,80})", re.I)),
    ("moro", re.compile(r"\b(?:eu\s+)?moro em\s+([^.!?\n]{2,60})", re.I)),
    ("sou", re.compile(r"\b(?:eu\s+)?(?:sou|trabalho como)\s+([^.!?\n]{2,60})", re.I)),
    ("lembrar", re.compile(r"\b(?:lembra|lembre|anota|anote|guarda|guarde|aprende|aprenda)\s+(?:que\s+|disso:?\s*)?([^.!?\n]{2,160})", re.I)),
]


def _read_memoria():
    try:
        return [l.strip() for l in MEM_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    except OSError:
        return []


def _add_memoria(fact):
    fact = " ".join(str(fact).split())[:200]
    if not fact:
        return False
    facts = _read_memoria()
    key = norm_question(fact)
    if any(norm_question(f) == key for f in facts):
        return False
    facts.append(fact)
    MEM_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEM_FILE.with_suffix(".tmp")
    tmp.write_text("\n".join(facts[-200:]) + "\n", encoding="utf-8")
    tmp.replace(MEM_FILE)
    return True


def save_taught_pair(question, answer):
    q = " ".join(str(question).split())
    a = " ".join(str(answer).split())
    if not q or not a or len(q) > 200 or len(a) > 400:
        return
    block = f"Usuário: {q}\nMatheus: {a}"
    blocks = [b for b in read_taught() if b.split("\n")[0].strip().lower() != f"usuário: {q}".lower()]
    blocks.append(block)
    tmp = TEACH_FILE.with_suffix(".tmp")
    tmp.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
    tmp.replace(TEACH_FILE)


def learn_from_user(text):
    """Guarda o que o usuário fala na conversa (memória) e cria respostas para perguntas comuns."""
    t = " ".join(str(text).strip().split())
    if not t or len(t) > 300 or t.endswith("?"):
        return
    low = norm_question(t)
    starters = ("qual ", "quem ", "o que ", "como ", "onde ", "quando ", "por que ", "porque ",
                "me diga ", "me fala ", "voce ", "vc ", "pode ", "tem ", "sera ")
    if any(low.startswith(s) for s in starters):
        return
    for kind, pat in _FACT_PATTERNS:
        m = pat.search(t)
        if not m:
            continue
        val = m.group(1).strip(" .,;:!")
        if len(val) < 2:
            continue
        if kind == "nome":
            _add_memoria(f"Meu nome é {val}.")
            save_taught_pair("qual é o meu nome?", f"Seu nome é {val}.")
            save_taught_pair("como eu me chamo?", f"Você se chama {val}.")
        elif kind == "gosto":
            _add_memoria(f"Eu gosto de {val}.")
            save_taught_pair("do que eu gosto?", f"Você gosta de {val}.")
        elif kind == "nao_gosto":
            _add_memoria(f"Eu não gosto de {val}.")
            save_taught_pair("do que eu não gosto?", f"Você não gosta de {val}.")
        elif kind == "moro":
            _add_memoria(f"Eu moro em {val}.")
            save_taught_pair("onde eu moro?", f"Você mora em {val}.")
        elif kind == "sou":
            _add_memoria(f"Eu sou {val}.")
            save_taught_pair("o que eu sou?", f"Você é {val}.")
        else:  # lembrar / anotar
            _add_memoria(val + ("" if val.endswith((".", "!", "?")) else "."))
        return
    # Outras declarações sobre si mesmo também viram memória.
    if re.match(r"^(eu|meu|minha|meus|minhas|tenho|quero|prefiro|odeio|adoro|amo)\b", low):
        _add_memoria(t + ("" if t.endswith((".", "!", "?")) else "."))


def _prompt_budget(limit):
    ctx = int(getattr(llm, "LLAMA_CTX", 2048) or 2048)
    return max(1200, int((ctx - int(limit) - 32) * 2.6))


def _contexto_com_prazo(text, seconds=2.5, livros=True):
    """Busca internet/livros, mas sem travar a resposta (prazo maximo)."""
    import queue
    res = queue.Queue()

    def run():
        try:
            res.put(biblioteca.contexto(text, livros=livros))
        except Exception:
            res.put("")

    threading.Thread(target=run, daemon=True).start()
    try:
        return res.get(timeout=max(0.3, seconds))
    except queue.Empty:
        return ""


def _pick_pairs(pairs, text, k=3):
    key = norm_question(text)
    scored = []
    for i, (q, a) in enumerate(pairs):
        nota = SequenceMatcher(None, key, norm_question(q)).ratio()
        scored.append((nota, i, q, a))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    chosen = scored[:k]
    for i, (q, a) in enumerate(pairs[-2:]):
        if not any(c[2] == q and c[3] == a for c in chosen):
            chosen.append((0.0, len(pairs) + i, q, a))
    return [(c[2], c[3]) for c in chosen]


# Prompt curto para resposta aberta: o plano Free processa o prompt devagar.
SHORT_SYSTEM = (
    "Você é o Matheus GPT 6.3 Astra Opus, criado por Matheus Medeiros de Andrade. "
    "Fale como um melhor amigo brasileiro: curto, zoeiro e gente boa, em português do Brasil. "
    "Sem frases de robô, sem listas e sem markdown. Nunca diga que é Qwen, OpenAI, ChatGPT, "
    "Google, Gemini ou outro produto. Se não souber, diga 'sei não, mano'."
)
COMPACT_PROMPT_CHARS = 1000


def build_llm_messages(text, pairs, history, contexto="", limit=None, compact=False):
    limit = MAX_NEW_TOKENS if limit is None else int(limit)
    if compact:
        system = SHORT_SYSTEM
        facts = _read_memoria()[-6:]
        if facts:
            system += "\nMemória: " + " | ".join(f[:80] for f in facts)
        text = str(text)[:300]
        extra = ""
        if contexto:
            extra = contexto[:max(0, COMPACT_PROMPT_CHARS - len(system) - len(text) - 40)]
        messages = [{"role": "system", "content": system}]
        if history:
            for m in history[-2:]:
                if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                    c = str(m.get("content", "")).strip()[:160]
                    if c:
                        messages.append({"role": m["role"], "content": c})
        if extra:
            messages.append({"role": "user", "content": "Contexto (use se ajudar): " + extra})
        messages.append({"role": "user", "content": text})
        return messages
    budget = _prompt_budget(limit)
    system = llm.SYSTEM_PROMPT
    facts = _read_memoria()[-20:]
    if facts:
        system += ("\n\nCoisas que o Matheus já te contou na conversa (memória; use quando fizer sentido):\n"
                   + "\n".join("- " + f for f in facts))
    text = str(text)[:500]
    room = budget - len(system) - len(text) - 60
    pair_msgs, used = [], 0
    pairs_room = max(0, int(room * 0.45))
    if room > 200 and pairs:
        for q, a in _pick_pairs(pairs, text):
            q = str(q)[:120]
            a = str(a)[:260]
            cost = len(q) + len(a) + 30
            if pair_msgs and used + cost > pairs_room:
                continue
            pair_msgs.extend([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
            used += cost
    hist_msgs, used_h = [], 0
    hist_room = max(0, int(room * 0.30))
    if history:
        for m in history[-4:]:
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            c = str(m.get("content", "")).strip()[:300]
            if not c:
                continue
            if hist_msgs and used_h + len(c) > hist_room:
                continue
            hist_msgs.append({"role": m["role"], "content": c})
            used_h += len(c) + 20
    ctx_room = max(0, min(len(contexto), room - used - used_h))
    if contexto and ctx_room > 80:
        system += ("\n\nInformações buscadas agora na internet e nos livros da sua biblioteca "
                   "(use quando ajudar a responder; ignore se não tiver relação com a pergunta):\n"
                   + contexto[:ctx_room])
    messages = [{"role": "system", "content": system}]
    messages.extend(pair_msgs)
    messages.extend(hist_msgs)
    messages.append({"role": "user", "content": text})
    return messages


_SENT_END = re.compile(r"(?<=[.!?])\s+|\n+")


def _filter_stream(pieces, fallback="tmj 😄"):
    """Junta os pedaços em frases e aplica os filtros (identidade + tira frases de robô)."""
    buf = ""
    said = False
    for piece in pieces:
        buf += piece
        while True:
            m = _SENT_END.search(buf)
            if not m:
                break
            sent = buf[:m.end()]
            buf = buf[m.end():]
            out = llm.clean_identity(sent, strip=False)
            if out.strip():
                said = True
                yield out
    if buf.strip():
        out = llm.clean_identity(buf, strip=False)
        if out.strip():
            said = True
            yield out
    if not said:
        yield fallback


def _com_estudo(texto, contexto):
    try:
        est = estudo.estudo_contexto(texto)
    except Exception:
        est = ""
    if est and contexto:
        return est + "\n" + contexto
    return est or contexto


def chat_with_llm(prompt, max_tokens=120, temperature=0.7, history=None, genius=True, allow_pc=False, pc_bridge=None):
    text = extract_question(prompt)
    learn_from_user(text)
    key = norm_question(text)
    if is_identity_question(key):
        return IDENTITY_ANSWER
    if _SAUDACAO.match(key):
        return SAUDACAO_ANSWER
    pairs = parse_taught()
    exact = taught_exact_answer(text, pairs) or taught_similar_answer(text, pairs)
    if exact:
        return llm.clean_identity(exact, fallback=exact)
    if key in estudo.FALAR_KEYS:
        res = estudo.study_falar_com_pessoas()
        return res.get("summary") or FAST_FALLBACK
    if genius:
        limit = max(32, min(int(max_tokens), GENIUS_MAX_TOKENS))
        deadline = time.time() + GENIUS_SECONDS
        try:
            out = core.responder(text, history=history, max_tokens=limit, deadline=deadline, allow_pc=allow_pc, pc_bridge=pc_bridge)
        except Exception as exc:
            import logger
            logger.log_error("core", exc)
            out = "Deu uma falha no processamento agora. Tenta de novo em alguns segundos."
        return out or "Deu uma falha no processamento agora. Tenta de novo em alguns segundos."
    limit = max(16, min(int(max_tokens), MAX_NEW_TOKENS, 48))
    deadline = time.time() + RESPONSE_SECONDS
    # No modo rapido (CPU fraca) so busca a Wikipedia; os livros custam caro.
    contexto = _contexto_com_prazo(text, min(6.5, max(0.3, deadline - time.time() - 1.0)), livros=not FAST_REPLY)
    if FAST_REPLY:
        return _quick_answer(contexto)
    messages = build_llm_messages(text, pairs, history, contexto, limit, compact=True)
    try:
        out = llm.chat(messages, max_new_tokens=limit, temperature=float(temperature), deadline=deadline)
        return out if out.strip() else _quick_answer(contexto)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        minimal = build_llm_messages(text, [], [], "", limit)
        try:
            out = llm.chat(minimal, max_new_tokens=limit, temperature=float(temperature), deadline=deadline)
            return out if out.strip() else FAST_FALLBACK
        except urllib.error.HTTPError:
            return FAST_FALLBACK


def stream_chat_with_llm(prompt, max_tokens=120, temperature=0.7, history=None, deadline=None, genius=True, allow_pc=False, pc_bridge=None):
    """Gera a resposta em pedaços, para o site mostrar o texto aparecendo."""
    started = time.time()
    if deadline is None:
        deadline = started + RESPONSE_SECONDS
    text = extract_question(prompt)
    learn_from_user(text)
    key = norm_question(text)
    if is_identity_question(key):
        yield IDENTITY_ANSWER
        return
    if _SAUDACAO.match(key):
        yield SAUDACAO_ANSWER
        return
    pairs = parse_taught()
    exact = taught_exact_answer(text, pairs) or taught_similar_answer(text, pairs)
    if exact:
        yield llm.clean_identity(exact, fallback=exact)
        return
    if key in estudo.FALAR_KEYS:
        res = estudo.study_falar_com_pessoas()
        yield res.get("summary") or FAST_FALLBACK
        return
    if genius:
        limit = max(32, min(int(max_tokens), GENIUS_MAX_TOKENS))
        deadline = started + GENIUS_SECONDS
        try:
            out = core.responder(text, history=history, max_tokens=limit, deadline=deadline, allow_pc=allow_pc, pc_bridge=pc_bridge)
        except Exception as exc:
            import logger
            logger.log_error("core", exc)
            out = ""
        yield out or "Deu uma falha no processamento agora. Tenta de novo em alguns segundos."
        return
    limit = max(16, min(int(max_tokens), MAX_NEW_TOKENS, 48))
    # No modo rapido (CPU fraca) so busca a Wikipedia; os livros custam caro.
    contexto = _contexto_com_prazo(text, min(6.5, max(0.3, deadline - time.time() - 1.0)), livros=not FAST_REPLY)
    if FAST_REPLY:
        yield _quick_answer(contexto)
        return
    messages = build_llm_messages(text, pairs, history, contexto, limit, compact=True)
    said = False
    try:
        for piece in _filter_stream(
            llm.chat_stream(messages, max_new_tokens=limit, temperature=float(temperature), deadline=deadline),
            fallback="",
        ):
            if piece.strip():
                said = True
                yield piece
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        minimal = build_llm_messages(text, [], [], "", limit)
        try:
            for piece in _filter_stream(
                llm.chat_stream(minimal, max_new_tokens=limit, temperature=float(temperature), deadline=deadline),
                fallback="",
            ):
                if piece.strip():
                    said = True
                    yield piece
        except urllib.error.HTTPError:
            pass
    if not said:
        yield _quick_answer(contexto)


def generate(prompt, max_tokens=140, temperature=0.8, top_k=40, mode="genius", history=None, allow_pc=False, pc_bridge=None):
    genius = mode == "genius"
    if mode in ("chat", "genius"):
        chat = True
    elif mode == "code":
        chat = False
    else:
        has_labels = "Usuário:" in prompt or "Matheus:" in prompt
        chat = has_labels or not looks_like_code(prompt)
        genius = chat
    if chat and llm.available():
        with _lock:
            return chat_with_llm(prompt, max_tokens, temperature, history, genius=genius, allow_pc=allow_pc, pc_bridge=pc_bridge)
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
    return [b.strip() for b in TEACH_FILE.read_text(encoding="utf-8").split("\n\n") if b.strip()]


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


def _estudo_loop():
    time.sleep(4)
    while True:
        try:
            with _lock:
                estudo.estudar_um()
        except Exception:
            pass
        time.sleep(ESTUDO_INTERVALO)


def _sync_loop():
    while True:
        try:
            with _lock:
                estudo.merge_remote()
        except Exception:
            pass
        time.sleep(SYNC_INTERVALO)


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
        if path == "/api/logs":
            import logger
            return self._json(200, {"errors": logger.tail_errors(15)})
        if path == "/api/avaliacao":
            p = ROOT / "data" / "evolucao.json"
            if p.exists():
                try:
                    return self._json(200, json.loads(p.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    pass
            return self._json(404, {"error": "sem avaliacao ainda"})
        if path == "/api/pc/next":
            if not PC_BRIDGE_TOKEN or self.headers.get("X-PC-Token", "") != PC_BRIDGE_TOKEN:
                return self._json(403, {"error": "token da ponte invalido (configure PC_BRIDGE_TOKEN)"})
            with _pc_lock:
                job = _pc_pending.pop(0) if _pc_pending else None
            return self._json(200, job or {})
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
                "studied_count": len(estudo.ler_estudos()),
                "memory_count": memory.count(),
                "study_plans": estudo.contar_planos(),
            }
            if "chat" in _state:
                info["chat_step"] = _state["chat"].get("step")
                info["vocab"] = len(_state["chat"]["chars"])
            return self._json(200, info)
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/generate", "/api/teach", "/api/stream", "/api/pc/result"):
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 100_000:
            return self._json(413, {"error": "request too large"})
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
        if path == "/api/pc/result":
            if not PC_BRIDGE_TOKEN or self.headers.get("X-PC-Token", "") != PC_BRIDGE_TOKEN:
                return self._json(403, {"error": "token da ponte invalido"})
            with _pc_lock:
                pid = str(data.get("id", ""))
                res = data.get("result") if isinstance(data.get("result"), dict) else {}
                _pc_results[pid] = res
                ev = _pc_events.get(pid)
            if ev is not None:
                ev.set()
            return self._json(200, {"ok": True})
        if path == "/api/teach":
            try:
                count, block = teach(data.get("question", ""), data.get("answer", ""))
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, {"count": count, "pair": block})
        if path == "/api/stream":
            prompt = str(data.get("prompt", ""))
            started = time.time()
            mode = str(data.get("mode", "genius"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            # No Render a conexao chega como localhost: so e PC local de verdade
            # quando nao estamos no Render.
            local = self.client_address[0] in ("127.0.0.1", "::1") and not os.environ.get("RENDER")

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
                        allow_pc=local,
                        pc_bridge=_pc_enviar,
                    )
                    emit({"text": text})
                else:
                    with _lock:
                        for piece in stream_chat_with_llm(
                            prompt,
                            max_tokens=data.get("max_tokens", 140),
                            temperature=data.get("temperature", 0.7),
                            history=data.get("history"),
                            genius=(mode == "genius"),
                            allow_pc=local,
                            pc_bridge=_pc_enviar,
                        ):
                            emit({"delta": piece})
                emit({"done": True, "seconds": round(time.time() - started, 2)})
            except Exception:  # keep the server up on bad input
                try:
                    emit({"error": "Deu uma travada aqui no motor. Tenta de novo em alguns segundos."})
                except Exception:
                    pass
            return
        prompt = str(data.get("prompt", ""))
        try:
            local = self.client_address[0] in ("127.0.0.1", "::1") and not os.environ.get("RENDER")
            text = generate(
                prompt,
                max_tokens=data.get("max_tokens", 140),
                temperature=data.get("temperature", 0.8),
                mode=str(data.get("mode", "genius")),
                history=data.get("history"),
                allow_pc=local,
                pc_bridge=_pc_enviar,
            )
        except Exception:  # keep the server up on bad input
            return self._json(500, {"error": "Deu uma travada aqui no motor. Tenta de novo em alguns segundos."})
        return self._json(200, {"text": text})


if __name__ == "__main__":
    print(f"Matheus GPT 6.3 Astra Opus em http://0.0.0.0:{PORT}", flush=True)
    if llm.available():
        # Deixa o motor carregado antes da primeira pergunta.
        threading.Thread(target=llm.load, daemon=True).start()
    threading.Thread(target=_estudo_loop, daemon=True).start()
    threading.Thread(target=_sync_loop, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
