"""Planner: classificacao de intencoes e plano de acao (Matheus AI V10).

Intencoes: saudacao, conversa_casual, pergunta simples/conhecimento_geral,
contextual, ambigua, matematica, pesquisa, comando (pc), programacao e memoria.
Caminhos: A (conhecimento interno -> Qwen), B (pesquisa externa), C (esclarecer).
"""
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
    r"(?: tudo certo| tudo bem| tudo bom| de boa| beleza| blz)?$")

_AMBIGUAS = {
    "eu", "eu oque", "eu oq", "eu que", "oque", "o que", "que", "como", "por que", "porque",
    "isso", "isto", "ele", "ela", "voce", "vc", "sim", "nao", "ta", "ok", "hmm", "e", "ahn",
    "ham", "coisa", "negocio",
}
_CONTEXTUAIS = (
    "e um ", "e uma ", "e o ", "e a ", "e os ", "e as ", "e de ", "e sobre ",
    "e por que", "e porque", "e como", "e quando", "e onde", "e quem", "e qual",
    "me explique melhor", "explique melhor", "explica melhor", "me explica melhor",
    "continua", "continue", "e agora", "e depois", "e entao", "por que isso",
    "porque isso", "e eu",
)
_PESQUISA_EXPLICITA = (
    "pesquise", "pesquisa ", "pesquisar", "procure", "busque", "buscar",
    "me pesquisa", "pesquisa:", "pesquisa ",
)
_ATUAL = (
    "hoje", "agora", "noticia", "noticias", "novidade", "novidades", "ultimas", "ultimo",
    "atual", "atualmente", "cotacao", "preco", "precos", "placar", "resultado do jogo",
    "quem ganhou", "2025", "2026", "essa semana", "este mes", "nesse momento",
)
_MEMORIA = (
    "meu nome", "como eu me chamo", "lembra de mim", "o que voce sabe sobre mim",
    "o que voce lembra", "minhas preferencias", "do que eu gosto", "onde eu moro",
    "o que eu sou", "lembra que", "anota que", "guarda que", "memoria",
)
_PROG = (
    "codigo", "programa", "programar", "funcao", "script", "python", "def ", "classe",
    "html", "css", "javascript", "sql", "algoritmo", "bug", "erro no codigo",
)
_PERGUNTA_INICIO = (
    "quem ", "o que ", "oq ", "que que ", "qual ", "quando ", "onde ", "por que ",
    "porque ", "como ", "para que ", "pra que ", "quanto ",
)
ESTUDAR = re.compile(
    r"(?i)^\s*(?:eu\s+)?(?:quero|queria|vamos|bora|pode|podia|me\s+ajuda\s+a)?\s*"
    r"(?:estudar|aprender)\s+(?:sobre\s+|o\s+tema\s+|mais\s+sobre\s+)?(.+?)\s*[.!]?\s*$")
ESTUDAR_CONTINUAR = re.compile(r"(?i)^\s*(?:continuar|continue|retomar|retome|voltar\s+a)\s+(?:o\s+)?estudo")
MEU_PLANO = re.compile(r"(?i)^\s*(?:qual\s+|ver\s+|mostrar\s+|meu\s+)?plano\s+de\s+estudo\b")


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
    t = re.sub(r"(?i)\bmultiplicado por\b", "*", t)
    t = re.sub(r"(?i)\bdividido por\b", "/", t)
    t = re.sub(r"(?i)\bvezes\b", "*", t)
    t = re.sub(r"(?i)\bmais\b", "+", t)
    t = re.sub(r"(?i)\bmenos\b", "-", t)
    t = re.sub(r"(?i)\belevado a\b", "**", t)
    if t and MATH_CHARS.match(t) and re.search(r"\d", t) and re.search(r"[+\-*/]", t):
        return t.strip()
    return ""


def needs_research(text):
    return plan(text).get("research", False)


def _is_followup(raw, key):
    if key in ("e ai", "eae"):
        return False
    if key == "e" or key.startswith("e "):
        return len(key.split()) >= 2
    return any(key.startswith(x) for x in _CONTEXTUAIS)


def plan(text, history=None, confirmado=False):
    raw = " ".join(str(text or "").strip().split())
    key = norm(raw)
    p = {"text": raw, "key": key, "steps": [], "research": False, "tools": [],
         "path": "A", "confirmado": confirmado}
    if not raw:
        p.update(intent="ambigua", path="C", steps=["interpretar", "esclarecer"])
        return p
    if SAUD.match(key):
        p.update(intent="saudacao", steps=["interpretar", "responder"])
        return p
    expr = extract_math(raw)
    if expr:
        p.update(intent="matematica", expr=expr, steps=["interpretar", "calcular", "responder"],
                 tools=["calculadora"])
        return p
    m = PC_MKDIR.match(raw)
    if m:
        p.update(intent="comando", path="A", action={"type": "mkdir", "arg": m.group(1)},
                 steps=["interpretar", "executar_no_pc", "verificar_resultado"], tools=["pc_controller"])
        return p
    m = PC_RUN.match(raw)
    if m:
        p.update(intent="comando", path="A", action={"type": "run", "arg": m.group(1)},
                 steps=["interpretar", "autorizar", "executar_no_pc", "verificar_resultado"],
                 tools=["pc_controller"])
        return p
    m = PC_OPEN.match(raw)
    if m and norm(m.group(1)) not in ("", "por favor"):
        p.update(intent="comando", path="A", action={"type": "open", "arg": m.group(1)},
                 steps=["interpretar", "executar_no_pc", "verificar_resultado"], tools=["pc_controller"])
        return p
    palavras = key.split()
    if key in _AMBIGUAS or len(palavras) <= 1 or key.startswith(("eu oque", "eu oq", "eu que")):
        p.update(intent="ambigua", path="C", steps=["interpretar", "esclarecer"])
        return p
    m = ESTUDAR.match(raw)
    if m and norm(m.group(1)) not in ("", "mais", "melhor", "mais sobre"):
        p.update(intent="estudo", path="A", topic=m.group(1).strip(), study_mode="novo",
                 steps=["interpretar", "montar_plano_de_estudo", "salvar_plano", "enfileirar_estudo"],
                 tools=["estudo"])
        return p
    if ESTUDAR_CONTINUAR.match(raw) or MEU_PLANO.match(raw):
        p.update(intent="estudo", path="A", topic="", study_mode="continuar",
                 steps=["interpretar", "consultar_plano_salvo"], tools=["estudo"])
        return p
    if _is_followup(raw, key):
        if history:
            p.update(intent="contextual", path="A", needs_history=True,
                     steps=["interpretar", "usar_historico", "qwen", "validar", "humanizar"],
                     tools=["memory", "qwen", "validator", "humanizer"])
        else:
            p.update(intent="ambigua", path="C", needs_history=True,
                     steps=["interpretar", "esclarecer"])
        return p
    if any(key.startswith(x) for x in _PESQUISA_EXPLICITA) or "pesquise" in palavras:
        p.update(intent="pesquisa", path="B", research=True,
                 steps=["interpretar", "pesquisar_fontes", "analisar_com_qwen", "validar", "humanizar"],
                 tools=["researcher", "memory", "qwen", "validator", "humanizer"])
        return p
    if any(w in f" {key} " for w in _ATUAL):
        p.update(intent="pesquisa", path="B", research=True,
                 steps=["interpretar", "pesquisar_fontes", "analisar_com_qwen", "validar", "humanizar"],
                 tools=["researcher", "memory", "qwen", "validator", "humanizer"])
        return p
    if any(x in key for x in _MEMORIA):
        p.update(intent="memoria", path="A",
                 steps=["interpretar", "consultar_memoria", "qwen", "humanizar"],
                 tools=["memory", "qwen", "humanizer"])
        return p
    if any(x in key for x in _PROG):
        p.update(intent="programacao", path="A",
                 steps=["interpretar", "qwen", "validar", "humanizar"],
                 tools=["memory", "qwen", "validator", "humanizer"])
        return p
    if "?" in raw or any(key.startswith(x) for x in _PERGUNTA_INICIO):
        p.update(intent="conhecimento_geral", path="A",
                 steps=["interpretar", "qwen", "validar", "humanizar"],
                 tools=["memory", "qwen", "validator", "humanizer"])
        return p
    p.update(intent="conversa_casual", path="A", needs_history=True,
             steps=["interpretar", "usar_historico", "qwen", "humanizar"],
             tools=["memory", "qwen", "humanizer"])
    return p
