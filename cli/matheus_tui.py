#!/usr/bin/env python3
"""Matheus GPT Codex TUI - interface no terminal inspirada no opencode.

Uso:
  matheus                      abre a interface no terminal
  matheus "pergunta"           responde uma pergunta e sai
  matheus -f arquivo.py "..."  anexa um arquivo a pergunta

So usa a biblioteca padrao do Python (curses) e fala com o motor local do
Matheus GPT em http://localhost:3000. Se o motor nao estiver ligado, ele
mesmo liga o servidor.
"""
import argparse
import curses
import json
import locale
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "1.1"
HOME = Path(os.environ.get("MATHEUS_HOME", str(Path(__file__).resolve().parent.parent))).resolve()
DEFAULT_URL = os.environ.get("MATHEUS_URL", "http://localhost:3000").rstrip("/")

AJUDA = """Matheus GPT Codex - comandos

  Digite sua pergunta e aperte Enter.
  /ajuda                         mostra esta ajuda
  /ler arquivo                   mostra o arquivo (ate 6000 caracteres)
  /rodar comando                 executa um comando (com confirmacao s/N)
  /salvar arquivo                salva a ultima resposta em um arquivo
  /ensinar pergunta :: resposta  ensina um par de pergunta e resposta
  /ls                            lista arquivos da pasta atual
  /pwd                           mostra a pasta atual
  /modelo                        mostra o motor e os pares ensinados
  /limpar                        limpa a conversa
  /sair                          fecha o programa

  Enter envia  |  setas <- -> mexem no texto  |  setas cima/baixo historico
  PgUp/PgDn rolagem  |  Ctrl+U limpa a linha  |  Ctrl+C sai
"""

EMOJI = {"😎": "B)", "😄": ":D", "😊": ":)", "🙂": ":)", "😂": ":D", "🤣": ":D",
         "☀️": "", "☀": "", "❤️": "<3", "❤": "<3", "👍": "+1", "🔥": "fogo"}


def sanitizar(texto):
    """Remove emojis e simbolos que quebram o desenho no terminal."""
    for k, v in EMOJI.items():
        texto = texto.replace(k, v)
    out = []
    for ch in texto:
        o = ord(ch)
        if ch in "\n\t":
            out.append(ch)
        elif o >= 0x1F000 or 0x2600 <= o <= 0x27BF or o in (0xFE0F, 0x200D):
            continue
        elif o < 32:
            continue
        else:
            out.append(ch)
    return "".join(out)


def wrap_text(texto, largura):
    """Quebra o texto em linhas de ate 'largura' caracteres."""
    largura = max(10, largura)
    linhas = []
    for par in texto.split("\n"):
        par = par.replace("\t", "    ").rstrip()
        if not par:
            linhas.append("")
            continue
        atual = ""
        for palavra in par.split(" "):
            cand = palavra if not atual else atual + " " + palavra
            if len(cand) <= largura:
                atual = cand
            else:
                if atual:
                    linhas.append(atual)
                while len(palavra) > largura:
                    linhas.append(palavra[:largura])
                    palavra = palavra[largura:]
                atual = palavra
        linhas.append(atual)
    return linhas or [""]


def status_get(url, timeout=2):
    try:
        with urllib.request.urlopen(url + "/api/status", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def garantir_motor(url):
    """Se o motor nao estiver no ar, liga o server.py desta pasta."""
    st = status_get(url)
    if st:
        return st
    servidor = HOME / "server.py"
    if not servidor.exists():
        return None
    print("Ligando o motor do Matheus GPT (pode levar alguns segundos)...", flush=True)
    log = open(HOME / "server.log", "ab")
    env = os.environ.copy()
    # Usa a porta da URL (padrao 3000); ignora PORT=0 ou invalido do ambiente.
    porta = 3000
    try:
        host = url.split("://", 1)[1].split("/", 1)[0]
        if ":" in host:
            p = int(host.rsplit(":", 1)[1])
            if 0 < p < 65536:
                porta = p
    except Exception:
        porta = 3000
    env["PORT"] = str(porta)
    subprocess.Popen(
        [sys.executable, str(servidor)],
        cwd=str(HOME), env=env, stdout=log, stderr=log, start_new_session=True,
    )
    for _ in range(240):
        time.sleep(0.5)
        st = status_get(url)
        if st:
            return st
    return None


def extrair_acoes(texto):
    acoes = []
    for linha in texto.splitlines():
        m = re.match(r"^\s*(?:ACAO|AÇÃO)\s*:?\s*(ler|rodar)\s+(.+?)\s*$", linha, re.I)
        if m:
            acoes.append((m.group(1).lower(), m.group(2).strip()))
    return acoes


def limpar_cercas(texto):
    t = texto.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\n(.*)\n```$", t, re.S)
    return m.group(1) if m else t


def stream_worker(url, payload, q, stop):
    """Lê /api/stream numa thread e manda os pedaços pela fila."""
    try:
        req = urllib.request.Request(
            url + "/api/stream",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        total = ""
        with urllib.request.urlopen(req, timeout=240) as r:
            for raw in r:
                if stop.is_set():
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if ev.get("delta"):
                    total += ev["delta"]
                    q.put(("delta", ev["delta"]))
                elif ev.get("text"):
                    total += ev["text"]
                    q.put(("delta", ev["text"]))
                elif ev.get("error"):
                    q.put(("error", str(ev["error"])))
                elif ev.get("done"):
                    break
        q.put(("done", total))
    except Exception as exc:
        q.put(("error", str(exc)))
        q.put(("done", ""))


def abreviar_pasta(p):
    home = str(Path.home())
    p = str(p)
    if p.startswith(home):
        p = "~" + p[len(home):]
    return p


class App:
    def __init__(self, stdscr, url, tokens, status):
        self.stdscr = stdscr
        self.url = url
        self.tokens = tokens
        self.mensagens = []
        self.historico = []
        self.linhas = []
        self.linhas_w = 0
        self.linhas_n = 0
        self.scroll = 0
        self.input = ""
        self.cursor = 0
        self.hist = []
        self.hist_idx = None
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.gerando = False
        self.pergunta_atual = ""
        self.ultima = ""
        self.confirm = None
        self.spin = 0
        self.engine = str(status.get("engine") or "?")
        self.backend = str(status.get("backend") or "")
        self.pares = int(status.get("taught_count") or 0)
        self.log_h = 0
        self.dirty = True
        self.need_rebuild = True
        self.rodando = True

    # ---------- visual ----------
    def iniciar_cores(self):
        curses.start_color()
        try:
            curses.use_default_colors()
            fundo = -1
        except curses.error:
            fundo = curses.COLOR_BLACK
        curses.init_pair(1, curses.COLOR_CYAN, fundo)
        curses.init_pair(2, curses.COLOR_GREEN, fundo)
        curses.init_pair(3, curses.COLOR_YELLOW, fundo)
        curses.init_pair(4, curses.COLOR_RED, fundo)
        curses.init_pair(5, curses.COLOR_BLACK, curses.COLOR_CYAN)
        curses.init_pair(6, curses.COLOR_BLACK, curses.COLOR_WHITE)

    def add(self, y, x, texto, attr=0):
        try:
            if x < 0:
                texto = texto[-x:]
                x = 0
            if x < curses.COLS - 1 and texto:
                self.stdscr.addnstr(y, x, texto, max(0, curses.COLS - 1 - x), attr)
        except curses.error:
            pass

    def rebuild(self, w):
        largura = max(20, w - 12)
        linhas = []
        nomes = {"user": ("Você", 1), "bot": ("Matheus", 2), "info": ("info", 3), "erro": ("erro", 4)}
        for role, texto in self.mensagens:
            nome, cor = nomes.get(role, ("info", 3))
            pref = nome + ": "
            partes = wrap_text(sanitizar(texto), largura)
            for i, p in enumerate(partes):
                if i == 0:
                    linhas.append((cor, pref, p, role))
                else:
                    linhas.append((cor, "  ", p, role))
        self.linhas = linhas
        self.linhas_w = w
        self.linhas_n = len(self.mensagens)
        self.need_rebuild = False

    def render(self):
        s = self.stdscr
        h, w = s.getmaxyx()
        s.erase()
        if h < 8 or w < 30:
            self.add(0, 0, "Janela muito pequena. Aumente o terminal.", curses.A_BOLD)
            s.refresh()
            return
        # barra de cima
        esq = " MATHEUS GPT 6.3 ASTRA OPUS  |  Codex " + VERSION + " "
        dirr = " " + abreviar_pasta(os.getcwd()) + " "
        espaco = max(1, w - len(esq) - len(dirr))
        barra = (esq + " " * espaco + dirr)[:w]
        self.add(0, 0, barra.ljust(w), curses.color_pair(5) | curses.A_BOLD)
        # area de conversa
        self.log_h = h - 3
        if self.need_rebuild or not self.linhas or self.linhas_w != w:
            self.rebuild(w)
        total = len(self.linhas)
        max_scroll = max(0, total - self.log_h)
        self.scroll = max(0, min(self.scroll, max_scroll))
        fim = total - self.scroll
        inicio = max(0, fim - self.log_h)
        for i, (cor, pref, texto, role) in enumerate(self.linhas[inicio:fim]):
            y = 1 + i
            cor_attr = curses.color_pair(cor)
            self.add(y, 1, pref, cor_attr | curses.A_BOLD)
            attr_txt = cor_attr if role in ("info", "erro") else 0
            self.add(y, 1 + len(pref), texto, attr_txt)
        if self.scroll > 0:
            aviso = " PgUp/PgDn: rolando (%d/%d) " % (self.scroll, max_scroll)
            self.add(1, max(0, w - len(aviso) - 1), aviso, curses.color_pair(6))
        # linha de entrada
        y_in = h - 2
        self.add(y_in, 0, "> ", curses.color_pair(1) | curses.A_BOLD)
        disp = w - 5
        ini = 0
        if self.cursor > disp:
            ini = self.cursor - disp
        visivel = sanitizar(self.input[ini:ini + disp])
        self.add(y_in, 2, visivel)
        col = 2 + min(self.cursor - ini, disp)
        # barra de baixo
        y_st = h - 1
        if self.confirm is not None:
            esq_st = " Executar: " + self.confirm + " ?  [s/N] "
        elif self.gerando:
            frames = "|/-\\"
            esq_st = " Matheus esta pensando " + frames[self.spin % 4] + " "
        else:
            esq_st = " Enter envia | setas: historico | PgUp/PgDn: rolagem | /ajuda "
        dir_st = " %s | %d pares " % (self.backend or self.engine, self.pares)
        esp = max(1, w - len(esq_st) - len(dir_st))
        st_line = (esq_st + " " * esp + dir_st)[:w]
        self.add(y_st, 0, st_line.ljust(w), curses.color_pair(6))
        try:
            s.move(y_in, min(col, w - 2))
            curses.curs_set(0 if self.gerando else 1)
        except curses.error:
            pass
        s.refresh()

    # ---------- estado ----------
    def info(self, texto):
        self.mensagens.append(("info", texto))
        self.dirty = True
        self.need_rebuild = True

    def atualizar_status(self):
        st = status_get(self.url, timeout=1.5)
        if st:
            self.engine = str(st.get("engine") or self.engine)
            self.backend = str(st.get("backend") or self.backend)
            try:
                self.pares = int(st.get("taught_count") or self.pares)
            except Exception:
                pass
        self.dirty = True

    def drain(self):
        while True:
            try:
                kind, val = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "delta":
                if self.mensagens and self.mensagens[-1][0] == "bot":
                    role, txt = self.mensagens[-1]
                    self.mensagens[-1] = ("bot", txt + val)
                else:
                    self.mensagens.append(("bot", val))
                self.dirty = True
                self.need_rebuild = True
            elif kind == "error":
                if self.mensagens and self.mensagens[-1][0] == "bot" and not self.mensagens[-1][1]:
                    self.mensagens.pop()
                self.mensagens.append(("erro", "Erro: " + val))
                self.dirty = True
                self.need_rebuild = True
            elif kind == "done":
                self.gerando = False
                if self.mensagens and self.mensagens[-1][0] == "bot" and not self.mensagens[-1][1]:
                    self.mensagens[-1] = ("erro", "Sem resposta do motor.")
                self.need_rebuild = True
                if val:
                    self.ultima = val
                    self.historico.append({"role": "user", "content": self.pergunta_atual})
                    self.historico.append({"role": "assistant", "content": val})
                    del self.historico[:-4]
                    for tipo, alvo in extrair_acoes(val):
                        self.info("O modelo pediu para " + tipo + " " + alvo + ". Digite /" + tipo + " " + alvo + " para executar.")
                self.dirty = True
                threading.Thread(target=self.atualizar_status, daemon=True).start()

    # ---------- envio ----------
    def enviar(self):
        texto = self.input.strip()
        self.input = ""
        self.cursor = 0
        self.hist_idx = None
        if not texto:
            return
        self.hist.append(texto)
        self.scroll = 0
        self.dirty = True
        if texto.startswith("/"):
            self.comando(texto)
            return
        self.mensagens.append(("user", texto))
        self.mensagens.append(("bot", ""))
        self.pergunta_atual = texto
        self.gerando = True
        self.stop.clear()
        payload = {
            "prompt": texto, "mode": "chat",
            "history": self.historico[-4:], "max_tokens": self.tokens, "temperature": 0.7,
        }
        threading.Thread(target=stream_worker, args=(self.url, payload, self.q, self.stop), daemon=True).start()

    def comando(self, texto):
        partes = texto.split(maxsplit=1)
        cmd = partes[0].lower()
        arg = partes[1].strip() if len(partes) > 1 else ""
        if cmd in ("/sair", "/exit", "/quit"):
            self.rodando = False
        elif cmd in ("/ajuda", "/help"):
            self.info(AJUDA.strip())
        elif cmd == "/limpar":
            self.mensagens = []
            self.linhas = []
            self.historico = []
            self.ultima = ""
            self.info("Conversa limpa. Manda a próxima.")
        elif cmd == "/pwd":
            self.info(os.getcwd())
        elif cmd == "/ls":
            try:
                itens = sorted(Path(".").iterdir(), key=lambda p: p.name.lower())
                self.info("  ".join(("D " if p.is_dir() else "") + p.name for p in itens) or "(pasta vazia)")
            except OSError as exc:
                self.info("Erro: " + str(exc))
        elif cmd == "/ler":
            if not arg:
                self.info("Uso: /ler arquivo")
            else:
                self.ler(arg)
        elif cmd == "/rodar":
            if not arg:
                self.info("Uso: /rodar comando")
            else:
                self.confirm = arg
        elif cmd == "/salvar":
            if not arg:
                self.info("Uso: /salvar arquivo")
            elif not self.ultima:
                self.info("Nada para salvar ainda.")
            else:
                try:
                    destino = Path(arg).expanduser()
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    destino.write_text(limpar_cercas(self.ultima) + "\n", encoding="utf-8")
                    self.info("Salvo em " + str(destino))
                except OSError as exc:
                    self.info("Erro ao salvar: " + str(exc))
        elif cmd == "/ensinar":
            if "::" not in arg:
                self.info("Uso: /ensinar pergunta :: resposta")
            else:
                q, a = [x.strip() for x in arg.split("::", 1)]
                self.ensinar(q, a)
        elif cmd in ("/modelo", "/status"):
            self.atualizar_status()
            self.info("Motor: " + self.engine + " (" + self.backend + ") | pares ensinados: " + str(self.pares))
        else:
            self.info("Comando desconhecido. Digite /ajuda.")

    def ler(self, caminho):
        p = Path(caminho).expanduser()
        if not p.exists() or not p.is_file():
            self.info("Arquivo nao encontrado: " + str(p))
            return
        try:
            conteudo = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            self.info("Erro ao ler: " + str(exc))
            return
        if len(conteudo) > 6000:
            self.info("--- " + caminho + " (primeiros 6000 de " + str(len(conteudo)) + " caracteres) ---\n" + conteudo[:6000] + "\n--- fim ---")
        else:
            self.info("--- " + caminho + " ---\n" + conteudo + "\n--- fim ---")
        self.historico.append({"role": "user", "content": "Conteudo de " + caminho + ":\n" + conteudo[:1500]})
        self.historico.append({"role": "assistant", "content": "Li o arquivo " + caminho + "."})
        del self.historico[:-4]

    def executar(self, cmd):
        self.info("$ " + cmd)
        try:
            feito = subprocess.run(cmd, shell=True, cwd=os.getcwd(), capture_output=True, text=True, timeout=120)
            saida = (feito.stdout or "") + (feito.stderr or "")
            saida = saida.strip()
            if len(saida) > 4000:
                saida = saida[:4000] + "\n...(cortado)"
            self.info((saida if saida else "(sem saida)") + "\n[codigo " + str(feito.returncode) + "]")
        except subprocess.TimeoutExpired:
            self.info("O comando passou de 120 s e foi interrompido.")
        except OSError as exc:
            self.info("Erro ao rodar: " + str(exc))

    def ensinar(self, pergunta, resposta):
        if not pergunta or not resposta:
            self.info("Uso: /ensinar pergunta :: resposta")
            return
        try:
            req = urllib.request.Request(
                self.url + "/api/teach",
                data=json.dumps({"question": pergunta, "answer": resposta}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            self.pares = int(d.get("count") or self.pares)
            self.info("Aprendi! Se perguntarem \"" + pergunta + "\" eu respondo: " + resposta)
        except Exception as exc:
            self.info("Erro ao ensinar: " + str(exc))

    # ---------- teclado ----------
    def tecla(self, ch):
        if self.confirm is not None:
            if isinstance(ch, str) and ch.lower() in ("s", "y"):
                cmd = self.confirm
                self.confirm = None
                self.executar(cmd)
            else:
                self.confirm = None
                self.info("Cancelado.")
            self.dirty = True
            return
        if isinstance(ch, str) and ch == "\x0c":  # Ctrl+L
            self.stdscr.clearok(True)
            self.dirty = True
            return
        if isinstance(ch, str) and ch == "\x15":  # Ctrl+U
            self.input = ""
            self.cursor = 0
            self.dirty = True
            return
        if isinstance(ch, str) and ch == "\x17":  # Ctrl+W
            antes = self.input[:self.cursor].rstrip()
            corte = antes.rfind(" ") + 1
            self.input = antes[:corte] + self.input[self.cursor:]
            self.cursor = corte
            self.dirty = True
            return
        if isinstance(ch, str) and ch in ("\n", "\r"):
            self.enviar()
            return
        if ch in (curses.KEY_ENTER,):
            self.enviar()
            return
        if ch == curses.KEY_BACKSPACE or (isinstance(ch, str) and ch == "\x7f") or (isinstance(ch, int) and ch == 127):
            if self.cursor > 0:
                self.input = self.input[:self.cursor - 1] + self.input[self.cursor:]
                self.cursor -= 1
            self.dirty = True
            return
        if ch == curses.KEY_DC:
            self.input = self.input[:self.cursor] + self.input[self.cursor + 1:]
            self.dirty = True
            return
        if ch == curses.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
            self.dirty = True
            return
        if ch == curses.KEY_RIGHT:
            self.cursor = min(len(self.input), self.cursor + 1)
            self.dirty = True
            return
        if ch in (curses.KEY_HOME, getattr(curses, "KEY_SHOME", -999)):
            self.cursor = 0
            self.dirty = True
            return
        if ch in (curses.KEY_END, getattr(curses, "KEY_SEND", -999)):
            self.cursor = len(self.input)
            self.dirty = True
            return
        if ch == curses.KEY_UP:
            if self.hist:
                self.hist_idx = len(self.hist) - 1 if self.hist_idx is None else max(0, self.hist_idx - 1)
                self.input = self.hist[self.hist_idx]
                self.cursor = len(self.input)
            self.dirty = True
            return
        if ch == curses.KEY_DOWN:
            if self.hist_idx is not None:
                self.hist_idx += 1
                if self.hist_idx >= len(self.hist):
                    self.hist_idx = None
                    self.input = ""
                else:
                    self.input = self.hist[self.hist_idx]
                self.cursor = len(self.input)
            self.dirty = True
            return
        if ch == curses.KEY_PPAGE:
            self.scroll += max(1, self.log_h - 2)
            self.dirty = True
            return
        if ch == curses.KEY_NPAGE:
            self.scroll = max(0, self.scroll - max(1, self.log_h - 2))
            self.dirty = True
            return
        if isinstance(ch, str) and ch.isprintable():
            self.input = self.input[:self.cursor] + ch + self.input[self.cursor:]
            self.cursor += 1
            self.dirty = True

    def run(self):
        self.iniciar_cores()
        s = self.stdscr
        s.keypad(True)
        s.nodelay(True)
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        self.info("Matheus GPT Codex " + VERSION + " no terminal. Digite sua pergunta ou /ajuda. Para sair: /sair.")
        ultimo_spin = 0.0
        try:
            while self.rodando:
                self.drain()
                if self.gerando and time.time() - ultimo_spin > 0.12:
                    self.spin += 1
                    ultimo_spin = time.time()
                    self.dirty = True
                if self.dirty:
                    self.render()
                    self.dirty = False
                try:
                    ch = s.get_wch()
                except curses.error:
                    time.sleep(0.03)
                    continue
                except KeyboardInterrupt:
                    break
                if ch == curses.KEY_RESIZE:
                    self.dirty = True
                    continue
                if isinstance(ch, str) and ch == "\x03":
                    break
                if self.gerando:
                    continue
                self.tecla(ch)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()


def modo_simples(url, texto, tokens):
    payload = {"prompt": texto, "mode": "chat", "history": [], "max_tokens": tokens, "temperature": 0.7}
    req = urllib.request.Request(
        url + "/api/stream",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if ev.get("delta"):
                    sys.stdout.write(ev["delta"])
                    sys.stdout.flush()
                elif ev.get("error"):
                    print("\nErro: " + str(ev["error"]))
                    return 1
        print()
        return 0
    except urllib.error.URLError as exc:
        print("Erro: nao consegui falar com o motor em " + url + ". Detalhe: " + str(exc))
        return 1


def main(argv=None):
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass
    parser = argparse.ArgumentParser(
        prog="matheus",
        description="Matheus GPT Codex - o Matheus GPT 6.3 Astra Opus no terminal.",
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

    url = DEFAULT_URL if args.url == DEFAULT_URL else args.url.rstrip("/")
    if args.pergunta:
        texto = " ".join(args.pergunta).strip()
        if args.arquivo:
            p = Path(args.arquivo).expanduser()
            if not p.exists() or not p.is_file():
                print("Arquivo nao encontrado: " + str(p))
                return 1
            conteudo = p.read_text(encoding="utf-8", errors="replace")[:3000]
            texto = "Arquivo " + args.arquivo + ":\n" + conteudo + "\n\nPergunta: " + texto
        if not garantir_motor(url):
            print("Nao consegui ligar o motor do Matheus GPT. Veja " + str(HOME / "server.log"))
            return 1
        return modo_simples(url, texto, args.tokens)

    if not sys.stdout.isatty() or not sys.stdin.isatty():
        print("A interface precisa de um terminal de verdade. Use: matheus \"sua pergunta\"")
        return 1
    st = garantir_motor(url)
    if not st:
        print("Nao consegui ligar o motor do Matheus GPT. Veja " + str(HOME / "server.log"))
        return 1
    try:
        curses.wrapper(lambda scr: App(scr, url, args.tokens, st).run())
    except curses.error as exc:
        print("Erro na interface: " + str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
