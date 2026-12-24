"""Core: cerebro central do Matheus AI V10.

Fluxo: ENTRADA -> INTERPRETACAO -> PLANEJAMENTO -> PESQUISA -> ANALISE (Qwen)
-> VALIDACAO -> HUMANIZACAO -> RESPOSTA.
"""
import ast
import operator

import humanizer
import llm
import logger
import memory
import pc_controller
import planner
import researcher
import validator

_SYSTEM = (
    "Você é o Matheus GPT 6.3 Astra Opus, criado por Matheus Medeiros de Andrade. "
    "Fale em português do Brasil, curto e natural, como um melhor amigo zoeiro. "
    "Use os dados pesquisados abaixo; NÃO invente fatos nem links. "
    "Se os dados não bastarem, diga com sinceridade o que não sabe. "
    "Nunca diga que é Qwen, OpenAI, ChatGPT, Google ou outro produto. "
    "Não use listas nem markdown."
)

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("expressao nao suportada")


def calcular(expr):
    try:
        val = _eval_node(ast.parse(expr, mode="eval"))
        if isinstance(val, float):
            val = round(val, 6)
            if val.is_integer():
                val = int(val)
        return f"Deu {val}."
    except Exception:
        return ""


def _perguntar_qwen(pergunta, contexto, max_tokens=120, deadline=None):
    messages = [{"role": "system", "content": _SYSTEM}]
    if contexto:
        messages.append({"role": "user", "content": "Dados pesquisados (use só o que tiver a ver):\n" + contexto[:2200]})
    messages.append({"role": "user", "content": pergunta})
    try:
        return llm.chat(messages, max_new_tokens=max_tokens, temperature=0.5, deadline=deadline)
    except Exception as exc:
        logger.log_error("qwen", exc)
        return ""


def _resposta_sem_modelo(sources, mem_hits):
    partes = []
    for s in sources[:2]:
        partes.append(f"{s['title']}: {s['text']}")
    if not partes and mem_hits:
        partes.append(mem_hits[0][1].get("texto", ""))
    if not partes:
        return ""
    return " ".join(partes)[:400]


def responder(pergunta, history=None, max_tokens=120, deadline=None, allow_pc=False):
    pergunta = " ".join(str(pergunta or "").split())
    if not pergunta:
        return "Manda a pergunta que eu tento te ajudar."
    confirmado = any(x in pergunta.lower() for x in ("sim, pode rodar", "pode rodar", "confirmo", "autorizo"))
    plano = planner.plan(pergunta, confirmado=confirmado)
    intent = plano.get("intent")
    logger.log_event("plano", intent, pergunta=pergunta[:120])
    if intent == "saudacao":
        return "Oi, Matheus! Tudo certo por aqui. E contigo? 😄"
    if intent == "matematica":
        r = calcular(plano.get("expr", ""))
        if r:
            return r
    if intent == "pc":
        if not allow_pc:
            return "Essa ação no PC só funciona quando você fala comigo pelo terminal no seu computador."
        res = pc_controller.executar(plano.get("action", {}), confirmado=bool(plano.get("confirmado")))
        if res.get("ok"):
            return res.get("message", "Feito.")
        return res.get("message") or res.get("error") or "Não consegui fazer isso."
    contexto_partes = []
    sources = []
    if plano.get("research"):
        try:
            res = researcher.research(pergunta)
            sources = res.get("sources", [])
            if res.get("context"):
                contexto_partes.append(res["context"])
        except Exception as exc:
            logger.log_error("researcher", exc)
    mem_hits = []
    try:
        mem_hits = memory.search(pergunta, k=2)
        for _, item in mem_hits:
            contexto_partes.append("Memória: " + item.get("texto", ""))
    except Exception as exc:
        logger.log_error("memory", exc)
    contexto = "\n".join(contexto_partes)
    resposta = ""
    if llm.available():
        resposta = _perguntar_qwen(pergunta, contexto, max_tokens=max_tokens, deadline=deadline)
    if not resposta or not resposta.strip():
        resposta = _resposta_sem_modelo(sources, mem_hits)
    if not resposta.strip():
        if plano.get("research"):
            resposta = "Não achei fontes confiáveis sobre isso agora. Já coloquei na minha fila de estudo pra aprender direitinho."
        else:
            resposta = "Me conta um pouco mais que eu tento te ajudar."
    final = humanizer.humanize(resposta, fallback=resposta)
    v = validator.validate(pergunta, final, sources)
    if not v["ok"]:
        if "link_sem_fonte" in v["problems"]:
            final = validator.strip_unknown_links(final, sources)
        if "vazou_nome_de_outro_modelo" in v["problems"] or "negou_identidade" in v["problems"]:
            final = humanizer.humanize(final, fallback=final)
        if "resposta_vazia" in v["problems"]:
            final = _resposta_sem_modelo(sources, mem_hits) or "Não consegui formular uma resposta agora."
        logger.log_event("validacao", ",".join(v["problems"]), pergunta=pergunta[:120])
    if sources:
        try:
            resumo = " ".join(s["text"] for s in sources[:2])[:600]
            memory.add(resumo, tipo="pesquisa",
                       fontes=[{"titulo": s.get("title"), "url": s.get("url")} for s in sources])
        except Exception as exc:
            logger.log_error("memory_add", exc)
    return final or "tmj 😄"
