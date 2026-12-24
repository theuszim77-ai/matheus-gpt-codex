"""Testes do Matheus AI V10 (intencoes, matematica, humanizer, validator, memoria, PC).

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

    # Intencoes
    check("saudacao", planner.plan("oi")["intent"] == "saudacao")
    check("ambigua_eu", planner.plan("eu")["intent"] == "ambigua" and planner.plan("eu")["path"] == "C")
    check("ambigua_eu_oque", planner.plan("eu oque")["intent"] == "ambigua")
    p = planner.plan("o que é um gato?")
    check("conhecimento_interno", p["intent"] == "conhecimento_geral" and not p["research"], str(p))
    p = planner.plan("o que é miojo?")
    check("miojo_interno", p["intent"] == "conhecimento_geral" and not p["research"], str(p))
    p = planner.plan("para que serve a lua?")
    check("lua_interno", p["intent"] == "conhecimento_geral" and not p["research"], str(p))
    p = planner.plan("e um cachorro?", history=[{"role": "user", "content": "o que é um gato?"}])
    check("contextual_cachorro", p["intent"] == "contextual" and not p["research"], str(p))
    p = planner.plan("e um cachorro?")
    check("followup_sem_historico_ambigua", p["intent"] == "ambigua", str(p))
    p = planner.plan("me explique melhor", history=[{"role": "user", "content": "o que é miojo?"}])
    check("contextual_explique", p["intent"] == "contextual", str(p))
    p = planner.plan("e por que isso acontece?", history=[{"role": "user", "content": "o que é miojo?"}])
    check("contextual_porque", p["intent"] == "contextual", str(p))
    p = planner.plan("pesquise as notícias de inteligência artificial de hoje")
    check("pesquisa_externa", p["intent"] == "pesquisa" and p["research"], str(p))
    p = planner.plan("quanto é 25 vezes 8?")
    check("matematica", p["intent"] == "matematica", str(p.get("expr")))
    p = planner.plan("crie uma pasta chamada TesteXYZ")
    check("pc_pasta", p["intent"] == "comando" and p["action"]["type"] == "mkdir", str(p.get("action")))
    p = planner.plan("abra a calculadora")
    check("pc_abrir", p["intent"] == "comando" and p["action"]["type"] == "open", str(p.get("action")))

    # Matematica
    check("math_1", core.calcular("2+2*3") == "Deu 8.", core.calcular("2+2*3"))
    check("math_2", core.calcular("25*8") == "Deu 200.", core.calcular("25*8"))
    check("math_3", core.calcular("2**4") == "Deu 16.", core.calcular("2**4"))

    # Humanizer preserva fatos
    orig = "A capital do Brasil é Brasília, com 2,8 milhões de habitantes em 2022."
    hum = humanizer.humanize("Se precisar de mais alguma informação, não hesite em perguntar! " + orig)
    check("humanizer_fatos", humanizer.preserves_facts(orig, hum) and "não hesite" not in hum, hum)

    # Validator
    v = validator.validate("oi", "", [])
    check("validator_vazio", not v["ok"] and "resposta_vazia" in v["problems"], str(v))
    v = validator.validate("oi", "Veja https://site-inventado.com/x", [{"url": "https://pt.wikipedia.org/wiki/Foo"}])
    check("validator_link_inventado", "link_sem_fonte" in v["problems"], str(v))
    v = validator.validate("oi", "Fonte: https://pt.wikipedia.org/wiki/Foo", [{"url": "https://pt.wikipedia.org/wiki/Foo"}])
    check("validator_link_fonte_ok", v["ok"], str(v))

    # Resposta de "eu" nao pode falar de fila de estudo
    r = core.responder("eu", allow_pc=False)
    check("eu_esclarece", "?" in r and "fila de estudo" not in r.lower(), r)

    # Memoria semantica
    memory.add("Fotossíntese é o processo em que plantas usam luz para produzir energia.",
               tipo="pesquisa", fontes=[{"titulo": "Fotossíntese", "url": "https://pt.wikipedia.org/wiki/Fotossíntese"}])
    hits = memory.search("como as plantas usam a luz na fotossintese?", k=1)
    check("memoria_busca", hits and "Fotossíntese" in hits[0][1]["texto"], str(hits[:1])[:120])
    if hits:
        memory.corrigir(hits[0][1]["id"], "Fotossíntese é o processo em que plantas usam luz para produzir glicose.")
        h2 = memory.search("fotossintese glicose", k=1)
        check("memoria_correcao", h2 and "glicose" in h2[0][1]["texto"], str(h2[:1])[:120])

    # PC Controller real (pasta temporaria)
    tmp = tempfile.mkdtemp()
    os.environ["PC_PASTA_BASE"] = tmp
    res = pc_controller.executar({"type": "mkdir", "arg": "Projetos"}, confirmado=False)
    check("pc_cria_pasta_real", res.get("ok") and os.path.isdir(os.path.join(tmp, "Projetos")), str(res))
    res = pc_controller.executar({"type": "run", "arg": "rm -rf /tmp/nao_existe_xyz"}, confirmado=False)
    check("pc_perigoso_pede_confirmacao", res.get("needs_confirmation") or res.get("needs_confirm") is True, str(res))

    ok = sum(1 for _, passed, _ in results if passed)
    total = len(results)
    for name, passed, detail in results:
        print(("PASS " if passed else "FAIL ") + name + (" :: " + str(detail) if detail and not passed else ""))
    print(f"\nResultado: {ok}/{total} ({round(100 * ok / total, 1)}%)")
    return ok == total


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
