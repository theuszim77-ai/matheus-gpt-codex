"""Researcher: pesquisa fontes reais na internet e devolve links e trechos."""
import json
import urllib.parse
import urllib.request

import biblioteca

UA = "MatheusGPT/6.3 (assistente pessoal)"
TIMEOUT = 6


def _get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def _limpar(texto, limite=900):
    t = " ".join(str(texto or "").split())
    if len(t) > limite:
        corte = t[:limite]
        p = max(corte.rfind(". "), corte.rfind("! "), corte.rfind("? "))
        t = corte[:p + 1] if p > 80 else corte.rstrip() + "..."
    return t


def wikipedia_sources(texto, limite=2):
    termo = biblioteca._termo_busca(texto) or str(texto)
    if len(termo) < 2:
        return []
    url = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": termo,
        "srlimit": 4, "format": "json", "utf8": 1,
    })
    try:
        data = json.loads(_get(url))
    except Exception:
        return []
    out = []
    for hit in data.get("query", {}).get("search", [])[:4]:
        titulo = hit.get("title", "")
        if not titulo:
            continue
        u2 = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
            "redirects": 1, "titles": titulo, "format": "json", "utf8": 1,
        })
        try:
            d2 = json.loads(_get(u2))
        except Exception:
            continue
        for page in d2.get("query", {}).get("pages", {}).values():
            ext = _limpar(page.get("extract"))
            if not ext or "pode referir-se a" in ext.lower():
                continue
            nome = page.get("title") or titulo
            out.append({
                "title": nome,
                "url": "https://pt.wikipedia.org/wiki/" + urllib.parse.quote(nome.replace(" ", "_")),
                "text": ext,
                "fonte": "Wikipédia",
            })
        if len(out) >= limite:
            break
    return out[:limite]


def duckduckgo_sources(texto, limite=2):
    termo = biblioteca._termo_busca(texto) or str(texto)
    url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode({
        "q": termo, "format": "json", "no_html": 1, "skip_disambig": 1,
    })
    try:
        data = json.loads(_get(url, timeout=5))
    except Exception:
        return []
    out = []
    if data.get("AbstractText") and data.get("AbstractURL"):
        out.append({
            "title": data.get("Heading") or termo,
            "url": data["AbstractURL"],
            "text": _limpar(data["AbstractText"]),
            "fonte": "DuckDuckGo",
        })
    for topic in data.get("RelatedTopics") or []:
        if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
            out.append({
                "title": topic["Text"].split(" - ", 1)[0][:80],
                "url": topic["FirstURL"],
                "text": _limpar(topic["Text"]),
                "fonte": "DuckDuckGo",
            })
        if len(out) >= limite:
            break
    return out[:limite]


def research(texto, max_sources=3):
    """Pesquisa em mais de uma fonte e devolve trechos com links reais."""
    sources = []
    seen = set()
    for fn in (wikipedia_sources, duckduckgo_sources):
        try:
            for s in fn(texto):
                u = s["url"].lower()
                if u not in seen:
                    seen.add(u)
                    sources.append(s)
        except Exception:
            pass
        if len(sources) >= max_sources:
            break
    sources = sources[:max_sources]
    contexto = "\n".join(
        f"[{s['fonte']}] {s['title']} ({s['url']}): {s['text']}" for s in sources
    )
    return {"query": texto, "sources": sources, "context": contexto[:2200], "ok": bool(sources)}
