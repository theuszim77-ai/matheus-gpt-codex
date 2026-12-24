"""Humanizer: deixa a resposta natural em portugues sem mudar fatos."""
import re

import llm

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numeros(texto):
    return _NUM.findall(str(texto or ""))


def humanize(text, fallback=None):
    """Remove frases de robo, corrige identidade e ajusta espacos/pontuacao."""
    t = " ".join(str(text or "").split())
    if not t:
        return fallback or "tmj 😄"
    out = llm.clean_identity(t, fallback=fallback)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if not out:
        return fallback or "tmj 😄"
    return out


def preserves_facts(original, humanizado):
    """Confere que todos os numeros da resposta original continuam na final."""
    nums_h = set(numeros(humanizado))
    return all(n in nums_h for n in numeros(original))
