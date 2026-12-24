"""Ponte local segura para o Matheus GPT controlar o PC (Zorin OS).

Roda no seu computador. Ela busca pedidos no servidor (Render ou local),
executa com pc_controller e devolve o resultado. Precisa do mesmo token
PC_BRIDGE_TOKEN configurado no servidor e aqui.

Uso:
  python3 ponte_pc.py                 # fica rodando, pede confirmacao no terminal
  python3 ponte_pc.py --confirmar     # autoriza comandos sensiveis automaticamente (cuidado)
  python3 ponte_pc.py --uma-vez       # processa um pedido e sai
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pc_controller

URL = os.environ.get("MATHEUS_URL", "https://matheus-gpt-6-3-astra-opus.onrender.com").rstrip("/")
TOKEN = os.environ.get("PC_BRIDGE_TOKEN", "").strip()


def _req(path, data=None, method=None):
    headers = {"X-PC-Token": TOKEN, "Content-Type": "application/json"}
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(URL + path, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8") or "{}")


def _confirmar_local(msg):
    if not sys.stdin.isatty():
        return False
    try:
        return input(msg + " [s/N] ").strip().lower() in ("s", "sim", "y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def processar(job, confirmar):
    action = job.get("action") or {}
    res = pc_controller.executar(action, confirmado=False)
    if res.get("needs_confirm") or res.get("needs_confirmacao"):
        if confirmar or _confirmar_local(res.get("message", "Confirmar ação?")):
            res = pc_controller.executar(action, confirmado=True)
        else:
            res = {"ok": False, "message": "Ação cancelada no PC (precisava de confirmação)."}
    try:
        _req("/api/pc/result", {"id": job.get("id"), "result": res})
    except Exception as exc:
        print("Erro ao devolver resultado:", exc, flush=True)
    return res


def loop(uma_vez=False, confirmar=False):
    if not TOKEN:
        print("Defina a variavel de ambiente PC_BRIDGE_TOKEN com o mesmo token do servidor.", flush=True)
        return 1
    print(f"Ponte do Matheus GPT ligada em {URL}. (Ctrl+C para sair)", flush=True)
    while True:
        try:
            job = _req("/api/pc/next")
        except Exception as exc:
            print("Sem conexao com o servidor:", exc, flush=True)
            job = {}
        if job.get("id"):
            res = processar(job, confirmar)
            print(f"[{job.get('id')}] {job.get('action')} -> {res.get('message') or res.get('error')}", flush=True)
            if uma_vez:
                return 0 if res.get("ok") else 1
        else:
            if uma_vez:
                return 0
            time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser(description="Ponte local do Matheus GPT")
    ap.add_argument("--uma-vez", action="store_true")
    ap.add_argument("--confirmar", action="store_true")
    ap.add_argument("--url", default="")
    args = ap.parse_args()
    global URL
    if args.url:
        URL = args.url.rstrip("/")
    return loop(uma_vez=args.uma_vez, confirmar=args.confirmar)


if __name__ == "__main__":
    raise SystemExit(main())
