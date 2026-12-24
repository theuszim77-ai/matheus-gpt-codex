"""Memoria de longo prazo com busca semantica por vetores (embeddings por hash).

Guarda conhecimentos, resumos, fontes com link, data, relacoes e correcoes em
data/memoria_v10.json. A busca usa similaridade de cosseno entre vetores de
palavras e trigramas (deterministicos via crc32), sem biblioteca externa.
"""
import json
import os
import re
import threading
import time
import unicodedata
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEM_FILE = Path(os.environ.get("MEMORY_FILE", str(ROOT / "data" / "memoria_v10.json")))
DIM = 256
_lock = threading.Lock()


def _norm(text):
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def _features(text):
    words = _norm(text).split()
    feats = list(words)
    for w in words:
        if len(w) >= 4:
            feats.extend(w[i:i + 3] for i in range(len(w) - 2))
    return feats


def embed(text):
    vec = [0.0] * DIM
    for f in _features(text):
        vec[zlib.crc32(f.encode("utf-8")) % DIM] += 1.0
    norma = sum(x * x for x in vec) ** 0.5
    if norma:
        vec = [x / norma for x in vec]
    return vec


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def _agora():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load():
    try:
        data = json.loads(MEM_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("itens"), list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"itens": [], "proximo_id": 1}


def _save(data):
    MEM_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEM_FILE.with_name(MEM_FILE.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(MEM_FILE)


def add(texto, tipo="conhecimento", fontes=None, relacoes=None):
    """Guarda um conhecimento com data, fontes e vetor. Devolve o id."""
    t = " ".join(str(texto or "").split())[:1500]
    if len(t) < 4:
        return None
    with _lock:
        data = _load()
        key = _norm(t)[:160]
        for it in data["itens"]:
            if _norm(it.get("texto", ""))[:160] == key:
                return it.get("id")
        nid = int(data.get("proximo_id") or 1)
        item = {
            "id": nid,
            "tipo": tipo,
            "texto": t,
            "fontes": fontes or [],
            "data": _agora(),
            "relacoes": relacoes or [],
            "vetor": [round(x, 4) for x in embed(t)],
        }
        data["itens"].append(item)
        data["proximo_id"] = nid + 1
        _save(data)
        return nid


def corrigir(item_id, novo_texto):
    """Corrige um conhecimento guardando a versao antiga no historico."""
    t = " ".join(str(novo_texto or "").split())[:1500]
    if len(t) < 4:
        return False
    with _lock:
        data = _load()
        for it in data["itens"]:
            if it.get("id") == item_id:
                it.setdefault("correcoes", []).append({"data": _agora(), "texto_antigo": it.get("texto", "")})
                it["texto"] = t
                it["vetor"] = [round(x, 4) for x in embed(t)]
                it["atualizado"] = _agora()
                _save(data)
                return True
        return False


def search(query, k=3, min_score=0.12):
    """Busca semantica: devolve [(score, item), ...] do mais parecido pro menos."""
    qv = embed(query)
    if not any(qv):
        return []
    data = _load()
    scored = []
    for it in data["itens"]:
        v = it.get("vetor") or embed(it.get("texto", ""))
        s = _cos(qv, v)
        if s >= min_score:
            scored.append((round(s, 4), it))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def count():
    return len(_load()["itens"])
