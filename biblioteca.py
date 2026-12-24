"""Internet e biblioteca de livros do Matheus GPT 6.3 Astra Opus.

- Baixa livros classicos em portugues (dominio publico) do Project Gutenberg.
- Busca resumos na Wikipedia em portugues e trechos dos livros quando voce
  faz uma pergunta.
So usa a biblioteca padrao do Python.
"""
import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOKS_DIR = Path(os.environ.get("BOOKS_DIR", str(ROOT / "data" / "books")))
UA = "MatheusGPT/6.3 (assistente local)"
TIMEOUT = 3

# Livros classicos em portugues do Project Gutenberg (dominio publico).
LIVROS = {
    "dom-casmurro": ("Dom Casmurro — Machado de Assis", 55752),
    "memorias-postumas": ("Memórias Póstumas de Brás Cubas — Machado de Assis", 54829),
    "quincas-borba": ("Quincas Borba — Machado de Assis", 55682),
    "papeis-avulsos": ("Papéis Avulsos (com O Alienista) — Machado de Assis", 57001),
    "o-cortico": ("O Cortiço — Aluísio Azevedo", 69187),
    "a-escrava-isaura": ("A Escrava Isaura — Bernardo Guimarães", 74475),
    "iracema": ("Iracema — José de Alencar", 67740),
    "o-guarani": ("O Guarani — José de Alencar", 67724),
    "os-maias": ("Os Maias — Eça de Queirós", 40409),
    "a-cidade-e-as-serras": ("A Cidade e as Serras — Eça de Queirós", 18220),
    "a-reliquia": ("A Relíquia — Eça de Queirós", 17515),
    "o-crime-do-padre-amaro": ("O Crime do Padre Amaro — Eça de Queirós", 31971),
}

_BOOK_CACHE = {"key": None, "paras": []}
_CTX_CACHE = {}


def _get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _norm(texto):
    s = unicodedata.normalize("NFKD", str(texto).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = "".join(c if c.isalnum() else " " for c in s)
    return " ".join(s.split())


def _url_gutenberg(gid):
    return f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"


def baixar_livros(forcar=False, verbose=True):
    """Baixa os livros que faltam para data/books. Devolve a lista de caminhos."""
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    baixados = []
    for slug, (titulo, gid) in LIVROS.items():
        dest = BOOKS_DIR / f"{slug}.txt"
        if dest.exists() and dest.stat().st_size > 10000 and not forcar:
            baixados.append(dest)
            continue
        try:
            if verbose:
                print(f"Baixando livro: {titulo}", flush=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(_get(_url_gutenberg(gid), timeout=60))
            tmp.replace(dest)
            baixados.append(dest)
        except Exception as exc:
            if verbose:
                print(f"  falhou {slug}: {exc}", flush=True)
    return baixados


def contar_livros():
    n = 0
    for slug in LIVROS:
        p = BOOKS_DIR / f"{slug}.txt"
        if p.exists() and p.stat().st_size > 10000:
            n += 1
    return n


def nomes_livros():
    return [titulo for slug, (titulo, _) in LIVROS.items()
            if (BOOKS_DIR / f"{slug}.txt").exists()]


def _limpar_livro(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="ignore")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for inicio, fim in (
        ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** END OF THE PROJECT GUTENBERG EBOOK"),
        ("*** START OF THIS PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK"),
    ):
        i = text.find(inicio)
        if i != -1:
            text = text[i + len(inicio):]
        j = text.find(fim)
        if j != -1:
            text = text[:j]
    return text


def _assinatura():
    if not BOOKS_DIR.exists():
        return ()
    return tuple(sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in BOOKS_DIR.glob("*.txt")
    ))


def _carregar_paragrafos():
    chave = _assinatura()
    if _BOOK_CACHE["key"] == chave:
        return _BOOK_CACHE["paras"]
    paras = []
    for slug, (titulo, _) in LIVROS.items():
        p = BOOKS_DIR / f"{slug}.txt"
        if not p.exists():
            continue
        try:
            texto = _limpar_livro(p.read_bytes())
        except OSError:
            continue
        for bloco in re.split(r"\n\s*\n", texto):
            bloco = " ".join(bloco.split())
            if 60 <= len(bloco) <= 1500:
                paras.append((titulo, bloco, _norm(bloco)))
    _BOOK_CACHE["key"] = chave
    _BOOK_CACHE["paras"] = paras
    return paras


_STOP = set(
    "para como qual quem onde quando porque sobre isso este esta desse dessa "
    "mais muito voce voces meu minha seu sua nosso nossa entre pelo pela "
    "tambem ainda depois antes agora entao coisa coisas fazer faz tem tinha "
    "ser esta estao sao foi eram era uma uns umas dos das nos nas pela".split()
)


def buscar_livros(texto, limite=700):
    """Procura trechos nos livros baixados que combinam com a pergunta."""
    palavras = [p for p in _norm(texto).split() if len(p) >= 4 and p not in _STOP]
    if not palavras:
        return ""
    palavras = list(dict.fromkeys(palavras))[:8]
    minimo = 1 if len(palavras) <= 2 else 2
    melhores = []
    for titulo, original, norm in _carregar_paragrafos():
        achou = 0
        for w in palavras:
            if w in norm:
                achou += 1
        if achou >= minimo:
            nota = achou * 10 + sum(min(norm.count(w), 5) for w in palavras)
            melhores.append((nota, titulo, original))
    if not melhores:
        return ""
    melhores.sort(key=lambda x: -x[0])
    vistos = set()
    partes = []
    for _, titulo, original in melhores:
        if titulo in vistos:
            continue
        vistos.add(titulo)
        trecho = original
        if len(trecho) > limite:
            corte = trecho[:limite]
            ponto = max(corte.rfind(". "), corte.rfind("! "), corte.rfind("? "))
            trecho = corte[:ponto + 1] if ponto > 80 else corte.rstrip() + "..."
        partes.append(f"Trecho de «{titulo}»: {trecho}")
        if len(partes) >= 2:
            break
    return " ".join(partes)


def _termo_busca(texto):
    s = " ".join(str(texto).split())
    s = re.sub(
        r"(?i)^\s*(por favor[, ]*|me\s+)?(fale|fala|diga|diz|conte|conta|explica|explique)"
        r"\s+(uma\s+curiosidade\s+(sobre\s+)?|curiosidade\s+(sobre\s+)?|sobre\s+|pra mim\s+|para mim\s+)?",
        "", s,
    )
    s = re.sub(r"(?i)^\s*curiosidades?\s+(sobre\s+)?", "", s)
    s = re.sub(
        r"(?i)^\s*(quem\s+foi|quem\s+é|quem\s+e|o\s+que\s+é|o\s+que\s+e|o\s+que\s+foi|"
        r"o\s+que|oq\s+é|oq\s+e|qual\s+é|qual\s+e|qual|quando|onde|como|por\s+que|porque)\s+",
        "", s,
    )
    s = re.sub(r"(?i)^(?:a|o|os|as|um|uma)\s+", "", s.strip())
    s = s.strip(" ?!.,;:")
    return s[:120]


def buscar_wikipedia(texto, limite=700):
    """Busca um resumo na Wikipedia em portugues. Devolve dict ou None."""
    termo = _termo_busca(texto)
    if len(termo) < 2:
        return None
    url = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": termo,
        "srlimit": 3, "format": "json", "utf8": 1,
    })
    data = json.loads(_get(url).decode("utf-8", "replace"))
    hits = data.get("query", {}).get("search", [])
    if not hits:
        return None
    # Entre os 3 primeiros, prefere o que tem mais palavras do termo no titulo/trecho.
    palavras = [p for p in _norm(termo).split() if len(p) >= 4]
    melhor, melhor_nota = hits[0], -1
    for h in hits:
        alvo = _norm(h.get("title", "") + " " + h.get("snippet", ""))
        nota = sum(1 for p in palavras if p in alvo)
        if nota > melhor_nota:
            melhor, melhor_nota = h, nota
    # Tenta o melhor resultado; se for página de desambiguação, tenta o próximo.
    ordenados = sorted(
        hits, key=lambda h: -sum(1 for p in palavras if p in _norm(h.get("title", "") + " " + h.get("snippet", "")))
    )
    ordenados = [melhor] + [h for h in ordenados if h is not melhor]
    for hit in ordenados[:3]:
        titulo = hit["title"]
        url = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
            "redirects": 1, "titles": titulo, "format": "json", "utf8": 1,
        })
        try:
            data = json.loads(_get(url).decode("utf-8", "replace"))
        except Exception:
            continue
        for page in data.get("query", {}).get("pages", {}).values():
            ext = " ".join((page.get("extract") or "").split())
            if not ext or "pode referir-se a" in ext.lower() or "desambigua" in ext.lower():
                continue
            if len(ext) > limite:
                corte = ext[:limite]
                ponto = max(corte.rfind(". "), corte.rfind("! "), corte.rfind("? "))
                ext = corte[:ponto + 1] if ponto > 80 else corte.rstrip() + "..."
            return {"title": page.get("title") or titulo, "text": ext}
    return None


def random_wikipedia(limite=800):
    """Pega um artigo aleatorio da Wikipedia em portugues (estudo continuo)."""
    url = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 1,
        "format": "json", "utf8": 1,
    })
    try:
        data = json.loads(_get(url, timeout=5).decode("utf-8", "replace"))
        hits = data.get("query", {}).get("random", [])
        if not hits:
            return None
        titulo = hits[0].get("title", "")
    except Exception:
        return None
    if not titulo:
        return None
    url2 = "https://pt.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
        "redirects": 1, "titles": titulo, "format": "json", "utf8": 1,
    })
    try:
        data = json.loads(_get(url2, timeout=8).decode("utf-8", "replace"))
    except Exception:
        return None
    for page in data.get("query", {}).get("pages", {}).values():
        ext = " ".join((page.get("extract") or "").split())
        if not ext or "pode referir-se a" in ext.lower():
            continue
        if len(ext) > limite:
            corte = ext[:limite]
            ponto = max(corte.rfind(". "), corte.rfind("! "), corte.rfind("? "))
            ext = corte[:ponto + 1] if ponto > 80 else corte.rstrip() + "..."
        return {"title": page.get("title") or titulo, "text": ext}
    return None


_SAUDACOES = {
    "oi", "ola", "bom dia", "boa tarde", "boa noite", "tudo bem", "tudo bom",
    "beleza", "blz", "e ai", "ta ai", "tudo certo", "obrigado", "valeu", "tchau",
    "flw", "oi tudo bem", "oi tudo bem?", "tudo bem e voce", "ta de boa",
}

_SEM_BUSCA = (
    "quem e voce", "qual e o seu nome", "qual seu nome", "quem te criou",
    "quem criou voce", "voce e o ", "voce e uma ia", "voce e humano",
    "voce tem acesso", "voce tem internet", "voce pode acessar", "voce quer ter acesso",
    "voce quer acesso", "me conta uma piada", "me conta outra piada", "me ajuda",
)


def deve_buscar(texto):
    """Diz se a pergunta parece de conhecimento geral e vale buscar na internet."""
    s = _norm(texto)
    if not s or len(s.split()) < 2:
        return False
    if s in _SAUDACOES:
        return False
    if any(s.startswith(x) for x in _SEM_BUSCA):
        return False
    if "tudo bem" in s or "ta de boa" in s:
        return False
    inicios = (
        "quem ", "o que ", "oq ", "que que ", "qual ", "quando ", "onde ",
        "por que ", "porque ", "como ", "fale sobre", "me fala", "me diga",
        "conte sobre", "me conta", "me explica", "explique ", "explica ",
        "curiosidade", "me diz",
    )
    if "?" in str(texto) or any(s.startswith(x) for x in inicios):
        return True
    return any(x in f" {s} " for x in (" o que ", " quem ", " onde ", " quando "))


def contexto(texto, max_chars=1400, livros=True):
    """Devolve um texto com dados da Wikipedia e dos livros, ou string vazia."""
    if not deve_buscar(texto):
        return ""
    chave = _norm(texto) + ("|L" if livros else "|W")
    if chave in _CTX_CACHE:
        return _CTX_CACHE[chave]
    partes = []
    try:
        wiki = buscar_wikipedia(texto)
        if wiki:
            partes.append(f"Resumo da Wikipédia ({wiki['title']}): {wiki['text']}")
    except Exception:
        pass
    if livros:
        try:
            trechos = buscar_livros(texto)
            if trechos:
                partes.append(trechos)
        except Exception:
            pass
    resultado = "\n".join(partes)[:max_chars]
    if len(_CTX_CACHE) > 200:
        _CTX_CACHE.clear()
    _CTX_CACHE[chave] = resultado
    return resultado


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "baixar":
        baixar_livros()
        print(f"Livros prontos: {contar_livros()}")
    elif len(sys.argv) > 1:
        print(contexto(" ".join(sys.argv[1:])) or "(nada encontrado)")
    else:
        print(f"Livros: {contar_livros()} de {len(LIVROS)}")
        for nome in nomes_livros():
            print("  -", nome)
