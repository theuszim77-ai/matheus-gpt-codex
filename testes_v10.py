"""Testes do Matheus AI V10 (raciocinio, matematica, interpretacao, codigo e conhecimento).

Roda: python3 testes_v10.py
"""
import os
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
os.environ.setdefault("MEMORY_FILE", os.path.join(tempfile.mkdtemp(), "memoria.json"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())

import core
import humanizer
import memory
import pc_controller
import planner
import validator


def run():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # Interpretacao / planejamento
    p = planner.plan("oi, tudo bem?")
    check("saudacao", p["intent"] == "saudacao", str(p["intent"]))
    p = planner.plan("quanto é 2+2*3?")
    check("matematica", p["intent"] == "matematica", str(p.get("expr")))
    p = planner.plan("o que é fotossíntese?")
    check("pesquisa", p["research"] and p["intent"] == "conhecimento", str(p["intent"]))
    p = planner.plan("crie uma pasta chamada TesteXYZ")
    check("pc_pasta", p["intent"] == "pc" and p["action"]["type"] == "mkdir", str(p.get("action")))
    p = planner.plan("abra a calculadora")
    check("pc_abrir", p["intent"] == "pc" and p["action"]["type"] == "open", str(p.get("action")))

    # Matematica
    check("math_1", core.calcular("2+2*3") == "Deu 8.", core.calcular("2+2*3"))
    check("math_2", core.calcular("(10+5)/3") == "Deu 5.", core.calcular("(10+5)/3"))
    check("math_3", core.calcular("2**4") == "Deu 16.", core.calcular("2**4"))

    # Humanizer preserva fatos
    orig = "A capital do Brasil é Brasília, com 2,8 milhões de habitantes em 2022."
    hum = humanizer.humanize("Se precisar de mais alguma informação, não hesite em perguntar! " + orig)
    check("humanizer_fatos", humanizer.preserves_facts(orig, hum) and "não hesite" not in hum, hum)
    check("humanizer_vazio", humanizer.humanize("") != "", "")

    # Validator
    v = validator.validate("oi", "", [])
    check("validator_vazio", not v["ok"] and "resposta_vazia" in v["problems"], str(v))
    v = validator.validate("oi", "Veja https://site-inventado.com/x", [{"url": "https://pt.wikipedia.org/wiki/Foo"}])
    check("validator_link_inventado", "link_sem_fonte" in v["problems"], str(v))
    v = validator.validate("oi", "Fonte: https://pt.wikipedia.org/wiki/Foo", [{"url": "https://pt.wikipedia.org/wiki/Foo"}])
    check("validator_link_fonte_ok", v["ok"], str(v))

    # Memoria semantica
    memory.add("Fotossíntese é o processo em que plantas usam luz para produzir energia.",
               tipo="pesquisa", fontes=[{"titulo": "Fotossíntese", "url": "https://pt.wikipedia.org/wiki/Fotossíntese"}])
    hits = memory.search("como as plantas usam a luz na fotossintese?", k=1)
    check("memoria_busca", hits and "Fotossíntese" in hits[0][1]["texto"], str(hits[:1])[:120])
    iid = hits[0][1]["id"] if hits else None
    if iid:
        memory.corrigir(iid, "Fotossíntese é o processo em que plantas usam luz para produzir glicose.")
        h2 = memory.search("fotossintese glicose", k=1)
        check("memoria_correcao", h2 and "glicose" in h2[0][1]["texto"], str(h2[:1])[:120])

    # PC Controller: cria pasta de verdade em pasta temporaria
    tmp = tempfile.mkdtemp()
    os.environ["PC_PASTA_BASE"] = tmp
    res = pc_controller.executar({"type": "mkdir", "arg": "Projetos"}, confirmado=False)
    check("pc_cria_pasta_real", res.get("ok") and os.path.isdir(os.path.join(tmp, "Projetos")), str(res))
    res = pc_controller.executar({"type": "run", "arg": "rm -rf /tmp/nao_existe_xyz"}, confirmado=False)
    check("pc_perigoso_pede_confirmacao", res.get("needs_confirm") is True, str(res))

    # Conhecimento geral com rede (pula se sem internet)
    try:
        r = core.responder("o que é fotossíntese?", allow_pc=False)
        check("conhecimento_geral", bool(r) and isinstance(r, str) and len(r) > 5, r[:100])
    except Exception as exc:
        check("conhecimento_geral", False, str(exc))

    ok = sum(1 for _, passed, _ in results if passed)
    total = len(results)
    for name, passed, detail in results:
        print(("PASS " if passed else "FAIL ") + name + (" :: " + str(detail) if detail and not passed else ""))
    print(f"\nResultado: {ok}/{total} ({round(100 * ok / total, 1)}%)")
    return ok == total


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
