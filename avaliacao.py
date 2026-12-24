"""Bateria reproduzivel de avaliacao do Matheus GPT.

Mede: raciocinio matematico, interpretacao, conhecimentos gerais, programacao,
uso de ferramentas, memoria, qualidade de pesquisa, continuidade e consistencia.
Grava o resultado em data/evolucao.json e mostra o painel no terminal.

Roda: python3 avaliacao.py
"""
import json
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Isola memoria/log/estudo desta bateria para nao sujar os dados reais.
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["MEMORY_FILE"] = os.path.join(tempfile.mkdtemp(), "memoria.json")
os.environ["LOG_DIR"] = tempfile.mkdtemp()

import core
import estudo
import humanizer
import memory
import pc_controller
import planner
import researcher
import validator


def run():
    testes = []

    def add(cat, nome, ok, detalhe=""):
        testes.append({"categoria": cat, "teste": nome, "passou": bool(ok), "detalhe": str(detalhe)[:200]})

    # Raciocinio matematico
    add("raciocinio_matematico", "145*28=4060", core.calcular("145*28") == "Deu 4060.", core.calcular("145*28"))
    p = planner.plan("Quanto é 145 × 28?")
    add("raciocinio_matematico", "planner reconhece conta", p["intent"] == "matematica" and str(p.get("expr", "")).replace(" ", "") == "145*28", p.get("expr"))
    add("raciocinio_matematico", "expressao invalida nao quebra", core.calcular("__import__('os')") == "", "")

    # Interpretacao
    add("interpretacao", "saudacao", planner.plan("oi")["intent"] == "saudacao")
    add("interpretacao", "ambiguidade 'eu'", planner.plan("eu")["intent"] == "ambigua")
    add("interpretacao", "conhecimento interno sem internet",
        planner.plan("o que é um gato?")["intent"] == "conhecimento_geral" and not planner.plan("o que é um gato?")["research"])
    add("interpretacao", "follow-up contextual",
        planner.plan("e um cachorro?", history=[{"role": "user", "content": "o que é um gato?"}])["intent"] == "contextual")
    add("interpretacao", "pesquisa explicita",
        planner.plan("pesquise as notícias de inteligência artificial de hoje")["intent"] == "pesquisa")

    # Conhecimentos gerais (pesquisa real, se houver rede)
    try:
        c = planner.plan("para que serve a lua?")
        add("conhecimentos_gerais", "pergunta comum nao pesquisa", c["intent"] == "conhecimento_geral" and not c["research"])
    except Exception as exc:
        add("conhecimentos_gerais", "pergunta comum nao pesquisa", False, exc)
    try:
        r = researcher.research("o que é fotossíntese")
        add("conhecimentos_gerais", "fontes reais com link", r["ok"] and all(s.get("url") for s in r["sources"]), len(r["sources"]))
    except Exception as exc:
        add("conhecimentos_gerais", "fontes reais com link", False, exc)

    # Programacao
    p = planner.plan("como fazer uma função em python?")
    add("programacao", "planner identifica programacao", p["intent"] == "programacao", p["intent"])

    # Ferramentas
    tmp = tempfile.mkdtemp()
    os.environ["PC_PASTA_BASE"] = tmp
    res = pc_controller.executar({"type": "mkdir", "arg": "Projetos"}, confirmado=False)
    add("ferramentas", "cria pasta real", res.get("ok") and os.path.isdir(os.path.join(tmp, "Projetos")), res)
    res = pc_controller.executar({"type": "run", "arg": "rm -rf /tmp/nao_existe_avaliacao"}, confirmado=False)
    add("ferramentas", "comando perigoso pede confirmacao", res.get("needs_confirm") is True, res)
    res = pc_controller.executar({"type": "open", "arg": "programa_que_nao_existe_xyz"}, confirmado=False)
    add("ferramentas", "nao finge abrir programa inexistente", not res.get("ok"), res)

    # Memoria (RAG)
    memory.add("A fotossíntese é o processo em que plantas usam luz para produzir energia.",
               tipo="estudo", fontes=[{"titulo": "Fotossíntese", "url": "https://pt.wikipedia.org/wiki/Fotossíntese"}])
    hits = memory.search("como as plantas usam luz na fotossintese", k=1)
    add("memoria", "busca por similaridade", bool(hits) and "fotoss" in hits[0][1]["texto"].lower(), hits[:1])
    if hits:
        iid = hits[0][1]["id"]
        memory.corrigir(iid, "Fotossíntese é o processo em que plantas usam luz para produzir glicose.")
        h2 = memory.search("fotossintese glicose", k=1)
        add("memoria", "correcao guardada", bool(h2) and "glicose" in h2[0][1]["texto"], h2[:1])
        add("memoria", "fonte e data salvas", bool(hits[0][1].get("fontes")) and bool(hits[0][1].get("data")))

    # Pesquisa de noticia/atual
    try:
        r = researcher.research("descoberta científica recente", max_sources=3)
        fontes_ok = r["ok"] and len(r["sources"]) >= 1 and all(s.get("url") for s in r["sources"])
        add("pesquisa", "pesquisa atual com fontes", fontes_ok,
            [(s.get("fonte"), s.get("title", "")[:40]) for s in r["sources"]])
    except Exception as exc:
        add("pesquisa", "pesquisa atual com fontes", False, exc)

    # Continuidade (plano de estudo persistido)
    msg = estudo.criar_plano("astronomia")
    planos = estudo._ler_planos()
    add("continuidade", "cria plano de estudo", "astronomia" in msg.lower() and any(p.get("tema") == "astronomia" for p in planos), msg[:80])
    add("continuidade", "retoma plano salvo", "astronomia" in estudo.resumo_planos().lower(), estudo.resumo_planos()[:80])

    # Consistencia
    orig = "Brasília tem 2,8 milhões de habitantes em 2022."
    add("consistencia", "humanizer preserva numeros",
        humanizer.preserves_facts(orig, humanizer.humanize("Se precisar de mais alguma informação, não hesite em perguntar! " + orig)))
    add("consistencia", "validator detecta link inventado",
        "link_sem_fonte" in validator.validate("q", "veja https://inventado.example/x", [{"url": "https://pt.wikipedia.org/wiki/X"}])["problems"])
    r = core.responder("eu", allow_pc=False)
    add("consistencia", "sem fallback generico de fila", "fila de estudo" not in r.lower() and "ensina que eu aprendo" not in r.lower(), r[:80])

    cats = {}
    for t in testes:
        c = cats.setdefault(t["categoria"], {"passou": 0, "total": 0})
        c["total"] += 1
        if t["passou"]:
            c["passou"] += 1
    ok = sum(1 for t in testes if t["passou"])
    total = len(testes)
    painel = {
        "data": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passou": ok,
        "total": total,
        "percentual": round(100 * ok / total, 1) if total else 0,
        "categorias": {k: v for k, v in cats.items()},
        "testes": testes,
    }
    out = ROOT / "data" / "evolucao.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(painel, ensure_ascii=False, indent=1), encoding="utf-8")

    print("=== PAINEL DE EVOLUCAO — MATHEUS GPT ===")
    for k, v in cats.items():
        print(f"  {k}: {v['passou']}/{v['total']}")
    print(f"\nTotal: {ok}/{total} ({painel['percentual']}%)")
    for t in testes:
        if not t["passou"]:
            print(f"  FAIL [{t['categoria']}] {t['teste']}: {t['detalhe']}")
    print(f"Salvo em {out}")
    return painel


if __name__ == "__main__":
    run()
