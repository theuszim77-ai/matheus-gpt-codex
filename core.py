"""Core: cerebro central do Matheus AI V10.

Fluxo: ENTRADA -> INTERPRETACAO -> PLANEJAMENTO -> CAMINHO (A conhecimento
interno / B pesquisa externa / C esclarecimento) -> ANALISE (Qwen com
retentativa controlada) -> VALIDACAO -> HUMANIZACAO -> RESPOSTA.
"""
import ast
import operator
import re
import time
from pathlib import Path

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
    "Responda usando o seu conhecimento e, quando houver dados pesquisados, use-os; "
    "NÃO invente fatos nem links. Se não souber, diga com sinceridade o que não sabe. "
    "Nunca diga que é Qwen, OpenAI, ChatGPT, Google ou outro produto. "
    "Não use listas nem markdown."
)
_EXTRA_CONTEXTO = (
    " A mensagem é continuação da conversa anterior: use o histórico para entender "
    "o que a pessoa quis dizer."
)

_CLARIFY = "Não entendi direito kkkk. Você quis dizer o quê? Me explica melhor que eu te respondo."
_CLARIFY_EU = "Você quis dizer o que sobre você? kkkk Manda a pergunta completa que eu te respondo."
_SEM_MODELO = "Deu uma falha no processamento agora (o modelo não respondeu a tempo). Tenta de novo em alguns segundos."
_SEM_FONTES = "Não achei fontes confiáveis sobre isso agora. Não vou inventar resposta."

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


def _memoria_usuario():
    try:
        p = Path(__file__).resolve().parent / "data" / "memoria.txt"
        linhas = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return " | ".join(linhas[-10:])
    except OSError:
        return ""


def _perguntar_qwen(pergunta, contexto, history, max_tokens=120, deadline=None,
                    contextual=False, intent="", tentativas=2):
    system = _SYSTEM + (_EXTRA_CONTEXTO if contextual else "")
    if intent == "programacao":
        system += " Se pedirem código, responda com um trecho curto e correto."
    messages = [{"role": "system", "content": system}]
    if history:
        for m in history[-4:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                c = str(m.get("content", "")).strip()[:300]
                if c:
                    messages.append({"role": m["role"], "content": c})
    if contexto:
        messages.append({"role": "user", "content": "Dados de apoio (use só o que tiver a ver):\n" + contexto[:2000]})
    messages.append({"role": "user", "content": pergunta})
    for n in range(max(1, int(tentativas))):
        try:
            out = llm.chat(messages, max_new_tokens=max_tokens, temperature=0.5, deadline=deadline)
            if out and out.strip():
                return out
            logger.log_event("qwen_vazio", intent=intent, tentativa=n + 1)
        except Exception as exc:
            logger.log_error("qwen", exc)
        if n + 1 < tentativas:
            time.sleep(min(1.0 * (n + 1), 2.0))
    return ""


def _resposta_sem_modelo(sources, mem_hits):
    partes = []
    for s in sources[:2]:
        partes.append(f"{s['title']}: {s['text']}")
    if not partes and mem_hits:
        partes.append(mem_hits[0][1].get("texto", ""))
    if not partes:
        return ""
    out = " ".join(partes)[:400]
    links = [s.get("url", "") for s in sources[:2] if s.get("url")]
    if links:
        out += " Fontes: " + " ".join(links)
    return out


def _explicar_conta(expr, key=""):
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)\s*", expr or "")
    if not m:
        return ""
    op = m.group(2)
    val = calcular(expr).replace("Deu ", "").rstrip(".")
    if not val:
        return ""
    if op == "*" and ("por que" in key or "porque" in key):
        return (f"Porque multiplicar {m.group(1)} por {m.group(3)} é somar {m.group(3)} "
                f"{m.group(1)} vezes. O resultado dá {val}.")
    nomes = {"+": "somar", "-": "subtrair", "*": "multiplicar", "/": "dividir"}
    return f"Claro! A conta era {m.group(1)} {op} {m.group(3)}: {nomes[op]} {m.group(1)} e {m.group(3)} dá {val}."


def _conta_do_historico(history):
    for m in reversed(history or []):
        if isinstance(m, dict) and m.get("role") == "user":
            e = planner.extract_math(str(m.get("content", "")))
            if e:
                return e
    return ""


def responder(pergunta, history=None, max_tokens=120, deadline=None, allow_pc=False, pc_bridge=None):
    pergunta = " ".join(str(pergunta or "").split())
    if not pergunta:
        return _CLARIFY
    confirmado = any(x in pergunta.lower() for x in ("sim, pode rodar", "pode rodar", "confirmo", "autorizo"))
    plano = planner.plan(pergunta, history=history, confirmado=confirmado)
    intent = plano.get("intent")
    logger.log_event("plano", intent, pergunta=pergunta[:120], path=plano.get("path"),
                     research=plano.get("research"))
    if intent == "saudacao":
        return "Oi, Matheus! Tudo certo por aqui. E contigo? 😄"
    if intent == "matematica":
        r = calcular(plano.get("expr", ""))
        if r:
            return r
    if intent == "estudo":
        import estudo
        try:
            if plano.get("study_mode") == "continuar":
                return estudo.resumo_planos()
            return estudo.criar_plano(plano.get("topic", ""))
        except Exception as exc:
            logger.log_error("estudo_plano", exc)
            return _SEM_MODELO
    if intent == "comando":
        action = plano.get("action", {})
        if allow_pc:
            res = pc_controller.executar(action, confirmado=bool(plano.get("confirmado")))
            if res.get("ok"):
                return res.get("message", "Feito.")
            return res.get("message") or res.get("error") or "Não consegui fazer isso."
        if pc_bridge is not None:
            return pc_bridge(action, pergunta)
        return "Essa ação no PC só funciona quando você fala comigo pelo terminal no seu computador."
    if intent == "ambigua":
        return _CLARIFY_EU if plano.get("key") in ("eu", "eu oque", "eu oq", "eu que") else _CLARIFY
    if intent == "contextual":
        conta = _conta_do_historico(history)
        key = plano.get("key", "")
        if conta and any(w in key for w in ("explique", "explica", "por que", "porque", "como")):
            exp = _explicar_conta(conta, key)
            if exp:
                return exp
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
        if not sources:
            logger.log_event("pesquisa_sem_fontes", pergunta=pergunta[:120])
            return _SEM_FONTES
    mem_hits = []
    try:
        mem_hits = memory.search(pergunta, k=2)
        for _, item in mem_hits:
            contexto_partes.append("Memória: " + item.get("texto", ""))
    except Exception as exc:
        logger.log_error("memory", exc)
    if intent == "memoria":
        fatos = _memoria_usuario()
        if fatos:
            contexto_partes.append("Coisas que o Matheus contou (memória): " + fatos)
    contexto = "\n".join(contexto_partes)
    resposta = ""
    if llm.available():
        limite = max_tokens if plano.get("research") else min(max_tokens, 60)
        prazo_modelo = deadline
        if sources:
            curto = time.time() + 15.0
            prazo_modelo = min(deadline, curto) if deadline else curto
        resposta = _perguntar_qwen(
            pergunta, contexto, history, max_tokens=limite, deadline=prazo_modelo,
            contextual=(intent == "contextual"), intent=intent,
        )
    if not resposta or not resposta.strip():
        if not sources and intent == "conhecimento_geral":
            # Recuperacao honesta: o Qwen nao respondeu a tempo; busca fontes reais.
            try:
                res2 = researcher.research(pergunta, max_sources=2)
                if res2.get("sources"):
                    logger.log_event("fallback_pesquisa", intent=intent, pergunta=pergunta[:120])
                    alt = _resposta_sem_modelo(res2["sources"], mem_hits)
                    if alt:
                        return humanizer.humanize("Achei nestas fontes: " + alt, fallback=alt)
            except Exception as exc:
                logger.log_error("researcher_fallback", exc)
        if sources:
            alt = _resposta_sem_modelo(sources, mem_hits)
            if alt:
                return humanizer.humanize(alt, fallback=alt)
        logger.log_event("falha_processamento", intent=intent, pergunta=pergunta[:120])
        return _SEM_MODELO
    bruto = resposta.strip()
    # Validacao antes da humanizacao (nao altera fatos).
    v = validator.validate(pergunta, bruto, sources)
    if not v["ok"]:
        if "link_sem_fonte" in v["problems"]:
            bruto = validator.strip_unknown_links(bruto, sources)
        if "vazou_nome_de_outro_modelo" in v["problems"] or "negou_identidade" in v["problems"]:
            bruto = llm.clean_identity(bruto, fallback="")
        if "resposta_vazia" in v["problems"]:
            bruto = _resposta_sem_modelo(sources, mem_hits) or ""
        logger.log_event("validacao", ",".join(v["problems"]), pergunta=pergunta[:120])
    final = humanizer.humanize(bruto, fallback="")
    if not humanizer.preserves_facts(bruto, final):
        final = bruto
    if not final or final.strip() in ("tmj 😄", "tmj"):
        if sources:
            final = _resposta_sem_modelo(sources, mem_hits)
        if not final or final.strip() in ("tmj 😄", "tmj"):
            logger.log_event("falha_humanizer", intent=intent)
            return _SEM_MODELO
    if sources:
        try:
            resumo = " ".join(s["text"] for s in sources[:2])[:600]
            memory.add(resumo, tipo="pesquisa",
                       fontes=[{"titulo": s.get("title"), "url": s.get("url")} for s in sources])
        except Exception as exc:
            logger.log_error("memory_add", exc)
    return final
