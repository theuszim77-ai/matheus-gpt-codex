"""Validator: verifica a resposta antes de entregar."""
import re

_ROBO_LEAK = re.compile(r"(?i)\b(openai|chatgpt|qwen|gemini|anthropic|claude|deepseek)\b")
_NEGOU = re.compile(r"(?i)n[aã]o\s+sou\s+(?:o\s+)?matheus")
_URL = re.compile(r"https?://[^\s)\]]+")


def validate(question, answer, sources=None):
    """Devolve {"ok": bool, "problems": [...]}."""
    problems = []
    text = str(answer or "").strip()
    if len(text) < 2:
        problems.append("resposta_vazia")
    if _ROBO_LEAK.search(text):
        problems.append("vazou_nome_de_outro_modelo")
    if _NEGOU.search(text):
        problems.append("negou_identidade")
    src_urls = [str(s.get("url", "")).rstrip("/.").lower() for s in (sources or []) if s.get("url")]
    if src_urls:
        for u in _URL.findall(text):
            u2 = u.rstrip(".,;:!?").rstrip("/").lower()
            if not any(u2 == s or u2.startswith(s) or s.startswith(u2) for s in src_urls):
                problems.append("link_sem_fonte")
                break
    return {"ok": not problems, "problems": problems}


def strip_unknown_links(answer, sources):
    """Remove links que nao vieram das fontes pesquisadas."""
    src_urls = [str(s.get("url", "")).lower().rstrip("/") for s in (sources or []) if s.get("url")]

    def repl(m):
        u = m.group(0).rstrip(".,;:!?").rstrip("/").lower()
        if any(s.startswith(u) or u.startswith(s) for s in src_urls):
            return m.group(0)
        return ""

    return " ".join(_URL.sub(repl, str(answer)).split())
