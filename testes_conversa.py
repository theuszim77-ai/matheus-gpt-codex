"""Testes conversacionais obrigatorios usando a aplicacao real (HTTP /api/stream).

Roda: python3 testes_conversa.py [url]
Sem url: sobe o server.py local numa porta livre, envia as 10 mensagens em
sequencia (com historico) e mostra as respostas.
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request


PERGUNTAS = [
    "Oi",
    "Eu",
    "O que é um gato?",
    "E um cachorro?",
    "O que é miojo?",
    "Para que serve a Lua?",
    "Quanto é 25 vezes 8?",
    "Pesquise as notícias de inteligência artificial de hoje.",
    "Me explique melhor.",
    "E por que isso acontece?",
]


def _porta_livre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream(url, texto, history, modo="genius"):
    body = json.dumps({"prompt": texto, "mode": modo, "history": history,
                       "max_tokens": 80, "temperature": 0.5}).encode("utf-8")
    req = urllib.request.Request(url + "/api/stream", data=body,
                                 headers={"Content-Type": "application/json"})
    inicio = time.time()
    total = ""
    with urllib.request.urlopen(req, timeout=150) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if ev.get("delta"):
                total += ev["delta"]
            elif ev.get("text"):
                total += ev["text"]
            elif ev.get("error"):
                total += "[erro] " + str(ev["error"])
            elif ev.get("done"):
                break
    return total.strip(), round(time.time() - inicio, 2)


def main():
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else ""
    proc = None
    if not url:
        porta = _porta_livre()
        env = os.environ.copy()
        env["PORT"] = str(porta)
        env["GENIUS_SECONDS"] = env.get("GENIUS_SECONDS", "20")
        proc = subprocess.Popen([sys.executable, "server.py"], env=env,
                                stdout=open("teste_servidor.log", "ab"), stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{porta}"
        for _ in range(60):
            try:
                with urllib.request.urlopen(url + "/api/status", timeout=2):
                    break
            except Exception:
                time.sleep(0.5)
    history = []
    saida = []
    try:
        for i, q in enumerate(PERGUNTAS, 1):
            resp, secs = stream(url, q, history[-4:])
            print(f"{i}. Usuário: {q}\n   Matheus ({secs}s): {resp}\n", flush=True)
            saida.append({"pergunta": q, "resposta": resp, "segundos": secs})
            if resp:
                history.append({"role": "user", "content": q})
                history.append({"role": "assistant", "content": resp})
                history = history[-4:]
    finally:
        if proc is not None:
            proc.terminate()
    with open("resultado_testes_conversa.json", "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
