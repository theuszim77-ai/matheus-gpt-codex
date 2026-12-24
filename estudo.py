"""Estudo continuo do Matheus GPT 6.3 Astra Opus.

Pesquisa temas na internet (Wikipedia em portugues), guarda os aprendizados em
data/estudos.txt e cria respostas em data/user_qa.txt. Roda no servidor e no
GitHub Actions (na nuvem), mesmo com o PC e o Render desligados.
"""
import json
import os
import re
import time
import unicodedata
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

import biblioteca

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", str(ROOT / "data")))
ESTUDO_FILE = DATA_DIR / "estudos.txt"
TEACH_FILE = DATA_DIR / "user_qa.txt"
FILA_FILE = DATA_DIR / "estudo_fila.txt"
PLANOS_FILE = DATA_DIR / "planos_estudo.json"
SYNC_URL = os.environ.get(
    "SYNC_URL",
    "https://raw.githubusercontent.com/theuszim77-ai/matheus-gpt-codex/aprendizado/data",
).rstrip("/")

FALAR_KEYS = (
    "como falar com pessoas", "como conversar com pessoas",
    "como falar melhor com as pessoas", "como ser mais humano",
    "como puxar assunto", "como manter uma conversa",
)
FALAR_TERMOS = [
    "Comunicação interpessoal", "Escuta ativa", "Linguagem corporal", "Empatia",
    "Inteligência emocional", "Simpatia", "Carisma", "Conversa", "Humor",
]

TEMA_INICIAIS = [
    "Comunicação", "Escuta ativa", "Linguagem corporal", "Empatia", "Inteligência emocional",
    "Filosofia", "História do Brasil", "Geografia do Brasil", "Sistema Solar", "Futebol",
    "Python (linguagem de programação)", "Saúde", "Alimentação", "Educação", "Matemática",
    "Física", "Química", "Biologia", "História da arte", "Música", "Cinema",
    "Literatura brasileira", "Tecnologia", "Informática", "Segurança da informação",
    "Economia", "Política", "Religião", "Esporte", "Jogos eletrônicos", "Astronomia",
    "Meio ambiente", "Psicologia", "Sociologia", "Antropologia", "Língua portuguesa",
    "Gramática", "Redação", "Culinária", "Viagem", "Finanças pessoais", "Direito",
    "Medicina", "Engenharia", "História mundial", "Mitologia", "Automóvel",
    "Música brasileira", "Cultura popular", "Empatia",
]
_TEMAS = list(dict.fromkeys(TEMA_INICIAIS + FALAR_TERMOS))


def norm_question(text):
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = "".join(c if c.isalnum() else " " for c in s)
    return " ".join(s.split())


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _parse_estudos(raw):
    out = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        tema = titulo = texto = ""
        for line in block.split("\n"):
            if line.startswith("Tema: "):
                tema = line[6:].strip()
            elif line.startswith("Título: "):
                titulo = line[8:].strip()
            elif line.startswith("Texto: "):
                texto = line[7:].strip()
        if tema:
            out.append({"tema": tema, "titulo": titulo or tema, "texto": texto})
    return out


def ler_estudos():
    try:
        return _parse_estudos(ESTUDO_FILE.read_text(encoding="utf-8"))
    except OSError:
        return []


def _salvar_estudos(estudos):
    blocos = [f"Tema: {e['tema']}\nTítulo: {e['titulo']}\nTexto: {e['texto']}" for e in estudos]
    _write(ESTUDO_FILE, "\n\n".join(blocos) + ("\n\n" if blocos else ""))


def _memorizar(tema, titulo, texto):
    """Guarda tambem na memoria RAG (com fonte e data) para recuperar depois."""
    if not texto:
        return
    try:
        import memory
        url = "https://pt.wikipedia.org/wiki/" + quote(str(titulo or tema).replace(" ", "_"))
        memory.add(str(texto)[:1200], tipo="estudo",
                   fontes=[{"titulo": titulo or tema, "url": url}], relacoes=[str(tema)][:80])
    except Exception:
        pass


def _salvar_estudo(tema, titulo, texto):
    tema = " ".join(str(tema).split())[:120]
    if not tema:
        return
    titulo = " ".join(str(titulo).split())[:120] or tema
    texto = " ".join(str(texto).split())[:1500]
    estudos = [e for e in ler_estudos() if norm_question(e["tema"]) != norm_question(tema)]
    estudos.append({"tema": tema, "titulo": titulo, "texto": texto})
    _salvar_estudos(estudos[-400:])
    _memorizar(tema, titulo, texto)


def _ler_planos():
    try:
        dados = json.loads(PLANOS_FILE.read_text(encoding="utf-8"))
        return dados if isinstance(dados, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _salvar_planos(planos):
    _write(PLANOS_FILE, json.dumps(planos[-50:], ensure_ascii=False, indent=1))


def contar_planos():
    return len(_ler_planos())


def criar_plano(tema):
    tema = " ".join(str(tema).strip(" .?!").split())[:80]
    if len(tema) < 2:
        return "Me fala o tema que você quer estudar, tipo: quero estudar astronomia."
    etapas = [f"o que é {tema}", f"história de {tema}", f"como funciona {tema}", f"curiosidades sobre {tema}"]
    planos = [p for p in _ler_planos() if norm_question(p.get("tema", "")) != norm_question(tema)]
    planos.append({
        "tema": tema,
        "criado": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "em andamento",
        "etapas": [{"tema": e, "feito": False} for e in etapas],
    })
    _salvar_planos(planos)
    fila = _ler_fila()
    for e in etapas:
        if not any(norm_question(t) == norm_question(e) for t in fila):
            fila.append(e)
    _escrever_fila(fila)
    return (f"Fechou! Montei seu plano de estudo de {tema}: " + "; ".join(etapas) +
            ". Salvei o plano e coloquei na fila de estudo. Quando quiser retomar, fala 'continuar estudo'.")


def _marcar_planos(tema):
    planos = _ler_planos()
    mudou = False
    for p in planos:
        for et in p.get("etapas", []):
            if not et.get("feito") and norm_question(et.get("tema", "")) == norm_question(tema):
                et["feito"] = True
                mudou = True
        if p.get("etapas") and all(e.get("feito") for e in p["etapas"]):
            p["status"] = "concluído"
    if mudou:
        _salvar_planos(planos)


def resumo_planos():
    planos = _ler_planos()
    if not planos:
        return "Você ainda não tem plano de estudo salvo. Fala 'quero estudar astronomia' que eu monto um."
    partes = []
    for p in planos[-3:]:
        etapas = p.get("etapas", [])
        feitos = sum(1 for e in etapas if e.get("feito"))
        partes.append(f"{p.get('tema')}: {feitos}/{len(etapas)} etapas estudadas ({p.get('status', 'em andamento')})")
    return "Seus planos de estudo: " + " | ".join(partes) + "."


def _ler_blocos():
    try:
        return [b.strip() for b in TEACH_FILE.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    except OSError:
        return []


def _chave_bloco(block):
    first = block.split("\n", 1)[0]
    if first.lower().startswith("usuário:"):
        return norm_question(first[7:])
    return norm_question(first)


def salvar_par(pergunta, resposta):
    q = " ".join(str(pergunta).split())[:200]
    a = " ".join(str(resposta).split())[:390]
    if not q or not a:
        return
    block = f"Usuário: {q}\nMatheus: {a}"
    chave = norm_question(q)
    blocos = [b for b in _ler_blocos() if _chave_bloco(b) != chave]
    blocos.append(block)
    _write(TEACH_FILE, "\n\n".join(blocos[-4000:]) + "\n\n")


def _resumo(texto, limite=300):
    t = " ".join(str(texto or "").split())
    if not t:
        return ""
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+", t) if f.strip()]
    out = ""
    for f in frases:
        if out and len(out) + len(f) + 1 > limite:
            break
        out = (out + " " + f).strip()
        if len(out) >= 80:
            break
    if len(out) > limite:
        out = out[:limite].rsplit(" ", 1)[0] + "..."
    return out


def _add_pairs(tema, texto):
    resumo = _resumo(texto, 330)
    if not resumo:
        return
    for q in (f"o que é {tema}?", f"me fala sobre {tema}", f"me explica {tema}", f"quem foi {tema}?"):
        salvar_par(q, resumo)


def estudo_contexto(text, max_chars=1400):
    key = norm_question(text)
    words = {w for w in key.split() if len(w) >= 4}
    hits = []
    for e in ler_estudos():
        if not e["texto"]:
            continue
        ek = norm_question(e["tema"])
        et = norm_question(e["titulo"] + " " + e["texto"])
        score = SequenceMatcher(None, key, ek).ratio() if ek else 0.0
        if ek and (ek in key or key in ek):
            score += 1.0
        score += 0.15 * min(sum(1 for w in words if w in et), 4)
        if score >= 0.45:
            hits.append((score, e))
    hits.sort(key=lambda x: -x[0])
    return "\n".join(f"{e['titulo']}: {e['texto']}" for _, e in hits[:2])[:max_chars]


def _ler_fila():
    try:
        return [l.strip() for l in FILA_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    except OSError:
        return []


def _escrever_fila(fila):
    _write(FILA_FILE, "\n".join(fila[-120:]) + ("\n" if fila else ""))


def enfileirar(text):
    tema = " ".join(str(text).strip(" .?!").split())[:100]
    if len(tema) < 3:
        return
    try:
        tema = biblioteca._termo_busca(tema) or tema
    except Exception:
        pass
    key = norm_question(tema)
    if len(key) < 3:
        return
    fila = _ler_fila()
    if any(norm_question(t) == key for t in fila):
        return
    fila.append(tema)
    _escrever_fila(fila)


def study_topic(tema):
    tema = " ".join(str(tema).strip(" .?!").split())[:120]
    if len(tema) < 2:
        return {"ok": False}
    try:
        wiki = biblioteca.buscar_wikipedia(tema, limite=1500)
    except Exception:
        wiki = None
    if not wiki:
        return {"ok": False}
    titulo, texto = wiki["title"], wiki["text"]
    _salvar_estudo(tema, titulo, texto)
    _add_pairs(tema, texto)
    _marcar_planos(tema)
    return {"ok": True, "topic": tema, "title": titulo}


def study_falar_com_pessoas():
    partes, titulos = [], []
    for termo in FALAR_TERMOS:
        try:
            wiki = biblioteca.buscar_wikipedia(termo, limite=900)
        except Exception:
            wiki = None
        if not wiki:
            continue
        titulo, texto = wiki["title"], wiki["text"]
        _salvar_estudo(titulo, titulo, texto)
        _add_pairs(titulo, texto)
        first = _resumo(texto, 140)
        if first:
            partes.append(f"{titulo}: {first}")
            titulos.append(titulo)
    if not partes:
        return {"ok": False}
    composto = " ".join(partes)
    _salvar_estudo("como falar com pessoas", "Como falar com pessoas", composto)
    answer = _resumo(composto, 390)
    for q in ("como falar com pessoas?", "como conversar com pessoas?",
              "como falar melhor com as pessoas?", "como ser mais humano?"):
        salvar_par(q, answer)
    return {"ok": True, "summary": answer, "topics": titulos}


def estudar_um():
    """Estuda um tema novo. Devolve True se fez algo."""
    feitos = {norm_question(e["tema"]) for e in ler_estudos()}
    if norm_question("como falar com pessoas") not in feitos:
        res = study_falar_com_pessoas()
        if not res.get("ok"):
            _salvar_estudo("como falar com pessoas", "", "")
        return True
    fila = _ler_fila()
    while fila:
        tema = fila[0]
        _escrever_fila(fila[1:])
        if norm_question(tema) not in feitos:
            res = study_topic(tema)
            if not res.get("ok"):
                _salvar_estudo(tema, "", "")
            return True
        fila = _ler_fila()
    for tema in _TEMAS:
        if norm_question(tema) not in feitos:
            res = study_topic(tema)
            if not res.get("ok"):
                _salvar_estudo(tema, "", "")
            return True
    wiki = None
    try:
        wiki = biblioteca.random_wikipedia(limite=1000)
    except Exception:
        wiki = None
    if wiki:
        titulo, texto = wiki["title"], wiki["text"]
        _salvar_estudo(titulo, titulo, texto)
        _add_pairs(titulo, texto)
        return True
    return False


def _baixar(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "MatheusGPT/6.3"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def merge_remote():
    """Puxa os aprendizados estudados na nuvem (branch aprendizado) e junta com os locais."""
    if not SYNC_URL:
        return 0
    mudou = 0
    try:
        remoto = _baixar(SYNC_URL + "/estudos.txt", timeout=12)
    except Exception:
        remoto = ""
    if remoto.strip():
        locais = ler_estudos()
        vistos = {norm_question(e["tema"]) for e in locais}
        for e in _parse_estudos(remoto):
            k = norm_question(e["tema"])
            if k not in vistos and e["texto"]:
                locais.append(e)
                vistos.add(k)
                mudou += 1
                _memorizar(e["tema"], e["titulo"], e["texto"])
        if mudou:
            _salvar_estudos(locais[-600:])
    try:
        remoto_qa = _baixar(SYNC_URL + "/user_qa.txt", timeout=12)
    except Exception:
        remoto_qa = ""
    if remoto_qa.strip():
        blocos = _ler_blocos()
        chaves = {_chave_bloco(b) for b in blocos}
        add = 0
        for b in [x.strip() for x in remoto_qa.split("\n\n") if x.strip()]:
            k = _chave_bloco(b)
            if k and k not in chaves:
                blocos.append(b)
                chaves.add(k)
                add += 1
        if add:
            _write(TEACH_FILE, "\n\n".join(blocos[-4000:]) + "\n\n")
            mudou += add
    return mudou
