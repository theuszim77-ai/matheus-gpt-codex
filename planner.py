"""Planner: interpreta a pergunta e monta um plano de acao."""
import re
import unicodedata

PC_MKDIR = re.compile(
    r"^\s*(?:por favor[, ]*)?(?:crie?|cria|faz|faça|criar)\s+(?:uma\s+)?pasta"
    r"(?:\s+chamada|\s+com\s+o\s+nome|\s+com\s+nome)?\s+(.+?)\s*[.!]?\s*$", re.I)
PC_OPEN = re.compile(
    r"^\s*(?:por favor[, ]*)?(?:abra|abre|abrir|inicie|inicia|ligue|liga)\s+"
    r"(?:o|a|os|as|um|uma)?\s*(.+?)\s*[.!]?\s*$", re.I)
PC_RUN = re.compile(
    r"^\s*(?:por favor[, ]*)?(?:rode|roda|execute|executa|executar)\s+"
    r"(?:o\s+comando\s+)?(.+?)\s*[.!]?\s*$", re.I)
MATH_WORDS = re.compile(
    r"^\s*(?:quanto\s+(?:é|e|vale)|quanto\s+faz|calcul[ae]|resultado\s+de)\s+(.+?)\??\s*$", re.I)
MATH_CHARS = re.compile(r"^[\s0-9+\-*/().%^]+$")
SAUD = re.compile(
    r"^(?:oi+|ola+|e ai|eae|salve|bom dia|boa tarde|boa noite|tudo bem|tudo bom|beleza|blz|"
    r"tudo certo|obrigad[oa]|valeu|tchau|flw)(?: matheus)?"
    r"(?: tudo bem| tudo bom| de boa| beleza| blz)?$")

_INICIOS_PESQUISA = (
    "quem ", "o que ", "oq ", "que que ", "qual ", "quando ", "onde ", "por que ",
    "porque ", "como ", "fale sobre", "me fala", "me diga", "conte sobre",
    "me conta", "me explica", "explique ", "explica ", "curiosidade", "me diz",
)


def norm(text):
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def extract_math(text):
    t = " ".join(str(text).split())
    m = MATH_WORDS.match(t)
    if m:
        t = m.group(1)
    t = t.replace("x", "*").replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", ".")
    if t and MATH_CHARS.match(t) and re.search(r"\d", t) and re.search(r"[+\-*/]", t):
        return t.strip()
    return ""


def needs_research(text):
    key = norm(text)
    if len(key.split()) < 2:
        return False
    if "?" in str(text) or any(key.startswith(x) for x in _INICIOS_PESQUISA):
        return True
    return any(x in f" {key} " for x in (" o que ", " quem ", " onde ", " quando "))


def plan(text, confirmado=False):
    raw = " ".join(str(text).strip().split())
    key = norm(raw)
    p = {"text": raw, "key": key, "steps": [], "research": False, "tools": [], "confirmado": confirmado}
    if SAUD.match(key):
        p["intent"] = "saudacao"
        p["steps"] = ["interpretar", "responder"]
        return p
    expr = extract_math(raw)
    if expr:
        p["intent"] = "matematica"
        p["expr"] = expr
        p["steps"] = ["interpretar", "calcular", "responder"]
        p["tools"] = ["calculadora"]
        return p
    m = PC_MKDIR.match(raw)
    if m:
        p["intent"] = "pc"
        p["action"] = {"type": "mkdir", "arg": m.group(1)}
        p["steps"] = ["interpretar", "executar_no_pc", "verificar_resultado"]
        p["tools"] = ["pc_controller"]
        return p
    m = PC_RUN.match(raw)
    if m:
        p["intent"] = "pc"
        p["action"] = {"type": "run", "arg": m.group(1)}
        p["steps"] = ["interpretar", "autorizar", "executar_no_pc", "verificar_resultado"]
        p["tools"] = ["pc_controller"]
        return p
    m = PC_OPEN.match(raw)
    if m and norm(m.group(1)) not in ("", "por favor"):
        p["intent"] = "pc"
        p["action"] = {"type": "open", "arg": m.group(1)}
        p["steps"] = ["interpretar", "executar_no_pc", "verificar_resultado"]
        p["tools"] = ["pc_controller"]
        return p
    if needs_research(raw):
        p["intent"] = "conhecimento"
        p["research"] = True
        p["steps"] = ["interpretar", "planejar", "pesquisar_fontes", "analisar_com_qwen", "validar", "humanizar"]
        p["tools"] = ["researcher", "memory", "qwen", "validator", "humanizer"]
    else:
        p["intent"] = "conversa"
        p["steps"] = ["interpretar", "memoria", "qwen", "validar", "humanizar"]
        p["tools"] = ["memory", "qwen", "validator", "humanizer"]
    return p
