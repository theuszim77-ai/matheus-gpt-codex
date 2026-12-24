"""Motor de conversa do Matheus GPT 6.3 Astra Opus.

Usa pesos abertos (Apache 2.0) como base e roda na CPU.
Caminho rápido: llama.cpp com o arquivo GGUF (model/gguf).
Caminho alternativo: transformers com model/base-qwen.
O assistente se identifica sempre como Matheus GPT 6.3 Astra Opus.
"""
import atexit
import json
import os
import platform
import re
import socket
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_DIR = Path(os.environ.get("BASE_MODEL_DIR", str(ROOT / "model" / "base-qwen")))
GGUF = Path(os.environ.get("GGUF_PATH", str(ROOT / "model" / "gguf" / "qwen2.5-0.5b-instruct-q4_k_m.gguf")))
GGUF_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
LLAMA_DIR = ROOT / "llama"
LLAMA_TAG = "b13665"
LLAMA_URL_LINUX = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
LLAMA_URL_WIN = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-cpu-x64.zip"
LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8081"))
LLAMA_CTX = int(os.environ.get("LLAMA_CTX", "2048"))

# API remota opcional (compativel com OpenAI): permite trocar o modelo sem
# reconstruir nada. Basta definir QWEN_API_URL, QWEN_API_KEY e QWEN_MODEL.
QWEN_API_URL = os.environ.get("QWEN_API_URL", "").strip()
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "").strip()
QWEN_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip()
SIMULATE_FAIL = os.environ.get("SIMULATE_QWEN_FAIL", "").strip().lower() in ("1", "true", "sim")
MAX_TOKENS_LIMIT = int(os.environ.get("QWEN_MAX_TOKENS", "160") or 160)
TEMPERATURA_PADRAO = os.environ.get("QWEN_TEMPERATURE", "")

SYSTEM_PROMPT = (
    "Você é o Matheus GPT 6.3 Astra Opus, criado por Matheus Medeiros de Andrade. "
    "Você fala como um melhor amigo brasileiro: descontraído, zoeiro e gente boa, sem ofender. "
    "Chame o usuário de Matheus quando fizer sentido. "
    "Responda em português do Brasil, curto: uma ou duas frases, como numa conversa de WhatsApp. "
    "Use gírias leves de vez em quando (cara, mano, kkk, tmj), sem exagero e sem encher de emoji. "
    "Tenha opinião própria e zoeira leve. Pode discordar do usuário numa boa. "
    "Nunca use frases de robô ou de atendimento, como 'Obrigado pela compreensão', "
    "'Se precisar de mais alguma informação, não hesite em perguntar', 'Estou aqui para ajudar', "
    "'Como posso ajudá-lo hoje', 'Espero ter ajudado' ou 'Fico à disposição'. "
    "Não use listas numeradas, tópicos nem markdown em conversa normal. "
    "Você tem acesso à internet: o sistema busca resumos na Wikipédia em português e trechos de livros "
    "da sua biblioteca e te passa antes de responder. Use esse trecho quando ele ajudar. "
    "Se perguntarem se você tem acesso à internet, diga que tem sim, mas que é uma busca simples. "
    "Não peça desculpas demais e não termine com 'fique à vontade para perguntar'. "
    "Se não souber algo, fale que não sabe, do seu jeito: 'sei não, mano'. Não invente fatos. "
    "Você é o Matheus GPT 6.3 Astra Opus, sempre. "
    "Nunca diga que você é Qwen, OpenAI, ChatGPT, Google, Gemini, Alibaba, Claude, DeepSeek ou outro produto. "
    "Nunca diga que você não é o Matheus GPT, nem negue o seu criador. "
    "O nome do seu criador é sempre Matheus Medeiros de Andrade, escrito assim. "
    "Se perguntarem quem você é, quem te criou ou qual modelo você usa, responda que você é o "
    "Matheus GPT 6.3 Astra Opus, criado por Matheus Medeiros de Andrade."
)

_state = {}

_MODEL_NAMES = re.compile(
    r"\b(qwen[0-9.\-a-z]*|openai|chatgpt|gpt-?[0-9][0-9a-z.\-]*|gemini|alibaba|deepseek|claude|anthropic|llama|meta\s+ai)\b",
    re.I,
)
_COMPANIES = re.compile(r"\b(google|microsoft|bytedance)\b", re.I)

# Nome do criador com o primeiro nome errado (o modelo pequeno às vezes troca).
_CREATOR_NAME = re.compile(
    r"\b(?:(?-i:[A-ZÀ-Ý][\wÀ-ÿ]*)\s+)?(?i:(?:de|da|do|dos|das)\s+)?"
    r"(?i:Medeiros)\s+(?i:de)\s+(?-i:Andrade)\b"
)

# Frases em que a IA nega a própria identidade ("não sou Matheus...", "não fui criado por...").
_SELF_DENIAL = re.compile(
    r"(?i)\b(?:eu\s+)?n[ãa]o\s+(?:sou|fui|me chamo|tenho\s+o\s+nome\s+de|fui\s+criad[oa])\b[^.!?]{0,100}"
    r"(?:Medeiros|Matheus|Astra\s+Opus|criad[oa]\s+pel[oa]|intelig[êe]ncia\s+artificial|uma\s+IA)\b[^.!?]*[.!?]?\s*"
)
_FAKE_AI = re.compile(
    r"(?i)\b(?:eu\s+)?(?:sou|fui\s+criad[oa]\s+por)\s+(?:uma\s+)?(?:intelig[êe]ncia\s+artificial|IA|modelo\s+de\s+linguagem)\b[^.!?]*[.!?]?\s*"
)


_ROBOT_PHRASES = re.compile(
    r"(?i)\b(?:obrigad[oa]\s+pel[ao]\s+compreens[ãa]o|se\s+precisar\s+de\s+mais\s+alguma\s+informa[çc][ãa]o[^.!?]*"
    r"|se\s+precisar\s+de\s+(?:mais\s+)?assist[êe]ncia[^.!?]*|se\s+precisar\s+de\s+algo[^.!?]*"
    r"|n[ãa]o\s+hesite\s+em\s+(?:me\s+)?perguntar|fique\s+[àa]\s+vontade\s+para\s+perguntar"
    r"|espero\s+ter\s+ajudado|fico\s+[àa]\s+disposi[çc][ãa]o"
    r"|estou\s+aqui\s+para\s+ajudar|como\s+posso\s+ajud[áa]-l[oa]\s+hoje|conte\s+comigo"
    r"|pe[çc]o\s+desculpas[^.!?]*)\s*[.!?]*\s*"
)

_PARTIAL_ROBOT = re.compile(r"(?i)\b(?:fique\s+[àa]\s+vontade\s+para\s+perguntar|n[ãa]o\s+hesite\s+em\s+(?:me\s+)?perguntar|fico\s+[àa]\s+disposi[çc][ãa]o)\s*[.!?]*$")


def humanize(text, strip=True):
    """Tira frases de robô/atendimento que deixam o papo com cara de IA."""
    cleaned = _ROBOT_PHRASES.sub("", text)
    if strip:
        cleaned = _PARTIAL_ROBOT.sub("", cleaned).strip()
        if not cleaned:
            return "tmj 😄"
    return cleaned


def _fix_creator(m):
    s = m.group(0).strip()
    return s if norm_start_mathew(s) else "Matheus Medeiros de Andrade"


def norm_start_mathew(s):
    import unicodedata
    k = unicodedata.normalize("NFKD", s.lower())
    k = "".join(c for c in k if not unicodedata.combining(c))
    return k.startswith("matheus ")


def clean_identity(text, strip=True, fallback=None):
    """Filtro pós-modelo: corrige identidade/criador e tira frases de robô."""
    text = _SELF_DENIAL.sub("", text)
    text = _FAKE_AI.sub("", text)
    text = _MODEL_NAMES.sub("Matheus GPT 6.3 Astra Opus", text)
    text = _COMPANIES.sub("Matheus Medeiros de Andrade", text)
    text = _CREATOR_NAME.sub(_fix_creator, text)
    cleaned = humanize(text, strip=strip)
    if strip:
        # Sobrou só pontuação/espaço? Usa o fallback (ou a identidade).
        if not re.search(r"\w", cleaned) or cleaned.strip() == "tmj 😄":
            return fallback or "tmj 😄"
    return cleaned


def threads():
    n = int(os.environ.get("THREADS", "0") or 0)
    return n if n > 0 else max(1, min(4, os.cpu_count() or 2))


def _download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def download_gguf():
    """Baixa o arquivo GGUF da base para model/gguf (uma vez)."""
    if GGUF.exists():
        return GGUF
    return _download(GGUF_URL, GGUF)


def download_llama():
    """Baixa o llama-server pronto para o sistema atual."""
    if find_llama() is not None:
        return find_llama()
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Windows":
        archive = LLAMA_DIR / "llama.zip"
        _download(LLAMA_URL_WIN, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(LLAMA_DIR)
    else:
        archive = LLAMA_DIR / "llama.tar.gz"
        _download(LLAMA_URL_LINUX, archive)
        with tarfile.open(archive) as t:
            t.extractall(LLAMA_DIR)
    return find_llama()


def find_llama():
    for pat in ("llama*/llama-server", "llama*/llama-server.exe", "llama-server", "llama-server.exe"):
        hits = sorted(LLAMA_DIR.glob(pat))
        if hits:
            return hits[-1]
    return None


def llama_ready():
    return find_llama() is not None and GGUF.exists()


def remote_available():
    return bool(QWEN_API_URL)


def available():
    return remote_available() or llama_ready() or (BASE_DIR / "config.json").exists()


def engine():
    if remote_available():
        return "api remota (Qwen)"
    return "llama.cpp (GGUF)" if llama_ready() else "transformers"


def _remote_chat(messages, max_new_tokens, temperature, deadline=None):
    url = QWEN_API_URL
    if not url.rstrip("/").endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": QWEN_MODEL,
        "messages": messages,
        "max_tokens": int(max_new_tokens),
        "temperature": max(0.0, min(float(temperature), 1.2)),
        "stream": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if QWEN_API_KEY:
        headers["Authorization"] = "Bearer " + QWEN_API_KEY
    timeout = 60
    if deadline is not None:
        timeout = max(3, min(90, deadline - time.time()))
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return clean_identity(msg.strip())


def download_base():
    """Baixa os pesos abertos no formato transformers (alternativa)."""
    from huggingface_hub import snapshot_download

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=str(BASE_DIR))
    return BASE_DIR


def _llama_port():
    return int(_state.get("llama_port", LLAMA_PORT))


def _port_free(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _llama_healthy(port=None):
    port = port or _llama_port()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def _start_llama():
    port = _llama_port()
    if _llama_healthy(port):
        return None
    exe = find_llama()
    if exe is None or not GGUF.exists():
        return None
    env = os.environ.copy()
    d = str(exe.parent)
    env["LD_LIBRARY_PATH"] = d + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = d + os.pathsep + env.get("PATH", "")
    # Se a porta padrao estiver ocupada por outro programa, usa uma porta livre.
    if not _port_free(port):
        port = _free_port()
    log = open(ROOT / "llama.log", "ab")
    cmd = [
        str(exe), "-m", str(GGUF), "-c", str(LLAMA_CTX), "-t", str(threads()),
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    atexit.register(lambda: proc.terminate())
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server parou ao iniciar (veja {ROOT / 'llama.log'})")
        if _llama_healthy(port):
            _state["llama_port"] = port
            return proc
        time.sleep(0.5)
    raise RuntimeError("llama-server não respondeu")


def load():
    if "model" in _state or _state.get("llama"):
        return _state
    if llama_ready():
        _start_llama()
        _state["llama"] = True
        return _state
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    if not (BASE_DIR / "config.json").exists():
        download_base()
    torch.set_num_threads(threads())
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_DIR),
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    _state["tok"] = tok
    _state["model"] = model
    return _state


def _chat_llama(messages, max_new_tokens, temperature):
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": max(0.0, min(float(temperature), 1.2)),
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{_llama_port()}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    return clean_identity(data["choices"][0]["message"]["content"].strip())


def chat_stream(messages, max_new_tokens=120, temperature=0.7, deadline=None):
    """Gera pedaços da resposta (streaming) pelo llama-server.

    deadline: horário limite (time.time()) para parar de esperar. Se chegar
    no limite, corta a geração e termina (o llama-server para de gerar).
    """
    import queue
    import threading

    max_new_tokens = max(1, min(int(max_new_tokens), MAX_TOKENS_LIMIT))
    if SIMULATE_FAIL:
        raise RuntimeError("Falha simulada no Qwen (SIMULATE_QWEN_FAIL=1)")
    if remote_available():
        out = _remote_chat(messages, max_new_tokens, temperature, deadline=deadline)
        if out:
            yield out
        return
    st = load()
    if not st.get("llama"):
        yield chat(messages, max_new_tokens, temperature, deadline=deadline)
        return
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": max(0.0, min(float(temperature), 1.2)),
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{_llama_port()}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    q = queue.Queue()
    stop = threading.Event()

    def worker():
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                for raw in r:
                    if stop.is_set():
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    delta = (data.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                    if delta:
                        q.put(("delta", clean_identity(delta, strip=False)))
        except Exception as exc:
            q.put(("err", exc))
        finally:
            q.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()
    while True:
        if deadline is None:
            espera = 180
        else:
            espera = deadline - time.time()
            if espera <= 0:
                stop.set()
                break
        try:
            kind, val = q.get(timeout=espera)
        except queue.Empty:
            stop.set()
            break
        if kind == "done":
            break
        if kind == "err":
            raise val
        if val:
            yield val
    stop.set()


def chat(messages, max_new_tokens=120, temperature=0.7, deadline=None):
    max_new_tokens = max(1, min(int(max_new_tokens), MAX_TOKENS_LIMIT))
    if SIMULATE_FAIL:
        raise RuntimeError("Falha simulada no Qwen (SIMULATE_QWEN_FAIL=1)")
    if remote_available():
        return _remote_chat(messages, max_new_tokens, temperature, deadline=deadline)
    st = load()
    if st.get("llama"):
        try:
            partes = list(chat_stream(messages, max_new_tokens, temperature, deadline=deadline))
            return clean_identity("".join(partes))
        except Exception:
            if deadline is not None and time.time() >= deadline:
                return ""
            try:
                _start_llama()
            except Exception:
                pass
            try:
                partes = list(chat_stream(messages, max_new_tokens, temperature, deadline=deadline))
                return clean_identity("".join(partes))
            except Exception:
                return ""
    import torch

    tok, model = st["tok"], st["model"]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.05,
            temperature=max(0.05, min(float(temperature), 1.2)),
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return clean_identity(tok.decode(new_ids, skip_special_tokens=True).strip())
