#!/usr/bin/env python3
"""Matheus GPT Codex - versao de terminal do Matheus GPT 6.3 Astra Opus.

Fala com o motor local do Matheus GPT (http://localhost:3000) e ajuda no
projeto da pasta atual: ler arquivos, rodar comandos e salvar respostas.
So usa a biblioteca padrao do Python.

Uso:
  matheus                      modo interativo
  matheus "pergunta"           responde uma pergunta e sai
  matheus -f arquivo.py "..."  anexa um arquivo a pergunta
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "1.0"
DEFAULT_URL = os.environ.get("MATHEUS_URL", "http://localhost:3000").rstrip("/")

AJUDA = """Matheus GPT Codex - comandos do terminal

  matheus                          abre o modo interativo
  matheus "pergunta"               resposta unica e sai
  matheus -f arquivo.py "pergunta" inclui o arquivo na pergunta
  matheus --versao                 mostra a versao
  matheus --ajuda                  mostra esta ajuda

No modo interativo:
  /ajuda            mostra esta ajuda
  /ler arquivo      mostra o arquivo (ate 8000 caracteres)
  /rodar comando    executa um comando na pasta atual (pede confirmacao)
  /salvar arquivo   salva a ultima resposta em um arquivo
  /ls               lista os arquivos da pasta atual
  /pwd              mostra a pasta atual
  /limpar           apaga o historico da conversa
  /sair             fecha o programa

O modelo tambem pode pedir acoes. Se a resposta tiver uma linha
"ACAO: ler arquivo" ou "ACAO: rodar comando", o programa pergunta antes
de executar. Nada roda sem a sua confirmacao.

Variavel de ambiente:
  MATHEUS_URL       endereco do motor (padrao http://localhost:3000)
"""


def conectar(url):
    return url.rstrip("/")


def perguntar(url, texto, historico, max_tokens=140, tempo_limite=180):
    dados = {
        "prompt": texto,
        "mode": "chat",
        "history": historico[-4:],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    req = urllib.request.Request(
        conectar(url) + "/api/generate",
        data=json.dumps(dados).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=tempo_limite) as r:
            return json.loads(r.read().decode("utf-8")).get("text", "")
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Nao consegui falar com o motor do Matheus GPT em "
            + conectar(url)
            + ". Rode instalar_matheus_codex.bat (ou iniciar_no_pc.bat) primeiro. Detalhe: "
            + str(exc)
        )
    except TimeoutError:
        raise RuntimeError("O motor demorou demais para responder. Tente de novo.")


def confirmar(pergunta):
    try:
        resp = input(pergunta + " [s/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return resp in ("s", "sim", "y", "yes")


def ler_arquivo(caminho, limite=8000):
    p = Path(caminho).expanduser()
    if not p.exists() or not p.is_file():
        print("Arquivo nao encontrado: " + str(p))
        return None
    try:
        texto = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print("Erro ao ler: " + str(exc))
        return None
    if len(texto) > limite:
        print("(mostrando os primeiros " + str(limite) + " caracteres de " + str(len(texto)) + ")")
        texto = texto[:limite]
    return texto


def rodar_comando(cmd):
    try:
        feito = subprocess.run(cmd, shell=True, cwd=os.getcwd())
        return feito.returncode
    except OSError as exc:
        print("Erro ao rodar: " + str(exc))
        return 1


def extrair_acoes(texto):
    acoes = []
    for linha in texto.splitlines():
        m = re.match(r"^\s*(?:ACAO|AÇÃO|ACAO:)\s*:?\s*(ler|rodar)\s+(.+?)\s*$", linha, re.I)
        if m:
            acoes.append((m.group(1).lower(), m.group(2).strip()))
    return acoes


def executar_acoes(acoes):
    for tipo, valor in acoes:
        if tipo == "ler":
            if confirmar("O modelo pediu para ler " + valor + ". Ler?"):
                conteudo = ler_arquivo(valor)
                if conteudo is not None:
                    print("\n--- " + valor + " ---")
                    print(conteudo)
                    print("--- fim ---\n")
        elif tipo == "rodar":
            if confirmar("O modelo pediu para rodar: " + valor + ". Rodar?"):
                print("(rodando...)")
                rodar_comando(valor)


def limpar_cercas(texto):
    t = texto.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\n(.*)\n```$", t, re.S)
    if m:
        return m.group(1)
    return t


def responder(url, pergunta, historico, max_tokens):
    print("Matheus pensando...", end="\r", flush=True)
    inicio = time.time()
    try:
        resposta = perguntar(url, pergunta, historico, max_tokens)
    except RuntimeError as exc:
        print(" " * 30, end="\r")
        print("Erro: " + str(exc))
        return ""
    print(" " * 30, end="\r")
    print(resposta)
    print("(" + str(round(time.time() - inicio, 1)) + " s)")
    historico.append({"role": "user", "content": pergunta})
    historico.append({"role": "assistant", "content": resposta})
    del historico[:-4]
    return resposta


def modo_interativo(url, max_tokens):
    print("Matheus GPT Codex " + VERSION + " - terminal")
    print("Pasta atual: " + os.getcwd())
    print('Digite sua pergunta ou "/ajuda". Para sair: /sair')
    print()
    historico = []
    ultima = ""
    while True:
        try:
            linha = input("matheus> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAte mais!")
            return 0
        if not linha:
            continue
        if not linha.startswith("/"):
            ultima = responder(url, linha, historico, max_tokens)
            if ultima:
                acoes = extrair_acoes(ultima)
                if acoes:
                    executar_acoes(acoes)
            continue
        partes = linha.split(maxsplit=1)
        cmd = partes[0].lower()
        arg = partes[1].strip() if len(partes) > 1 else ""
        if cmd in ("/sair", "/exit", "/quit"):
            print("Ate mais!")
            return 0
        if cmd in ("/ajuda", "/help"):
            print(AJUDA)
        elif cmd == "/limpar":
            historico.clear()
            ultima = ""
            print("Historico apagado.")
        elif cmd == "/pwd":
            print(os.getcwd())
        elif cmd == "/ls":
            for item in sorted(Path(".").iterdir(), key=lambda p: p.name.lower()):
                print(("  " if item.is_file() else "D ") + item.name)
        elif cmd == "/ler":
            if not arg:
                print("Uso: /ler arquivo")
                continue
            conteudo = ler_arquivo(arg)
            if conteudo is not None:
                print("--- " + arg + " ---")
                print(conteudo)
                print("--- fim ---")
                historico.append({"role": "user", "content": "Conteudo de " + arg + ":\n" + conteudo[:1500]})
                historico.append({"role": "assistant", "content": "Li o arquivo " + arg + "."})
                del historico[:-4]
        elif cmd == "/rodar":
            if not arg:
                print("Uso: /rodar comando")
                continue
            if confirmar("Rodar: " + arg + "?"):
                rodar_comando(arg)
        elif cmd == "/salvar":
            if not arg:
                print("Uso: /salvar arquivo")
                continue
            if not ultima:
                print("Nada para salvar ainda.")
                continue
            destino = Path(arg).expanduser()
            if destino.exists() and not confirmar(str(destino) + " ja existe. Sobrescrever?"):
                continue
            try:
                destino.parent.mkdir(parents=True, exist_ok=True)
                destino.write_text(limpar_cercas(ultima) + "\n", encoding="utf-8")
                print("Salvo em " + str(destino))
            except OSError as exc:
                print("Erro ao salvar: " + str(exc))
        elif cmd in ("/modelo", "/status"):
            try:
                with urllib.request.urlopen(conectar(url) + "/api/status", timeout=10) as r:
                    d = json.loads(r.read().decode("utf-8"))
                print("Motor: " + str(d.get("engine")) + " (" + str(d.get("backend")) + ")")
                print("Pares ensinados: " + str(d.get("taught_count")))
            except Exception as exc:
                print("Nao consegui ler o status: " + str(exc))
        else:
            print("Comando desconhecido. Digite /ajuda.")


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(
        prog="matheus",
        description="Matheus GPT Codex - Matheus GPT 6.3 Astra Opus no terminal.",
        add_help=False,
    )
    parser.add_argument("-h", "--ajuda", "--help", action="store_true")
    parser.add_argument("-v", "--versao", "--version", action="store_true")
    parser.add_argument("-f", "--arquivo", default="")
    parser.add_argument("-n", "--tokens", type=int, default=140)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("pergunta", nargs="*")
    args = parser.parse_args(argv)

    if args.ajuda:
        print(AJUDA)
        return 0
    if args.versao:
        print("Matheus GPT Codex " + VERSION)
        return 0

    url = conectar(args.url)
    if args.pergunta:
        texto = " ".join(args.pergunta).strip()
        if args.arquivo:
            conteudo = ler_arquivo(args.arquivo, limite=3000)
            if conteudo is None:
                return 1
            texto = "Arquivo " + args.arquivo + ":\n" + conteudo + "\n\nPergunta: " + texto
        historico = []
        resposta = responder(url, texto, historico, args.tokens)
        if resposta:
            acoes = extrair_acoes(resposta)
            if acoes:
                executar_acoes(acoes)
        return 0
    return modo_interativo(url, args.tokens)


if __name__ == "__main__":
    sys.exit(main())
