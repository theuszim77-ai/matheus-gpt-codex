"""PC Controller: executa acoes reais no Zorin OS, com autorizacao para acoes sensiveis."""
import os
import re
import shutil
import subprocess
from pathlib import Path

APPS = {
    "calculadora": ["gnome-calculator"],
    "bloco de notas": ["gnome-text-editor"],
    "editor de texto": ["gnome-text-editor"],
    "arquivos": ["nautilus"],
    "terminal": ["gnome-terminal"],
    "configuracoes": ["gnome-control-center"],
    "configurações": ["gnome-control-center"],
    "navegador": ["xdg-open", "https://www.google.com"],
    "firefox": ["firefox"],
    "chromium": ["chromium"],
    "chromium browser": ["chromium-browser"],
    "camera": ["cheese"],
    "câmera": ["cheese"],
    "musica": ["rhythmbox"],
    "música": ["rhythmbox"],
}
DANGEROUS = (
    "rm ", "sudo ", "dd ", "mkfs", "shutdown", "reboot", "poweroff",
    "apt ", "apt-get", "pip install", "chmod ", "chown ", "mv /", "> /",
)


def executar(action, confirmado=False):
    """Executa uma acao real e devolve {"ok", "message"/"error"}."""
    tipo = (action or {}).get("type")
    arg = str((action or {}).get("arg", "")).strip()
    if tipo == "open":
        nome = arg.lower()
        cmd = APPS.get(nome) or ([nome] if re.fullmatch(r"[a-z0-9_.-]+", nome) else None)
        if not cmd or not shutil.which(cmd[0]):
            return {"ok": False, "error": f"Não achei o programa '{arg}' instalado neste PC."}
        try:
            subprocess.Popen(cmd, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"ok": True, "message": f"Abri {arg} aqui no seu PC."}
        except Exception as exc:
            return {"ok": False, "error": f"Deu erro ao abrir {arg}: {exc}"}
    if tipo == "mkdir":
        nome = re.sub(r"[^\w\sÀ-ÿ.-]", "", arg).strip() or "Nova pasta"
        base = Path(os.environ.get("PC_PASTA_BASE", str(Path.home())))
        destino = base / nome
        try:
            destino.mkdir(parents=True, exist_ok=True)
            if destino.is_dir():
                return {"ok": True, "message": f"Pasta criada em {destino}."}
            return {"ok": False, "error": "Não consegui criar a pasta."}
        except OSError as exc:
            return {"ok": False, "error": f"Erro ao criar pasta: {exc}"}
    if tipo == "run":
        cmd = arg
        perigoso = any(d in cmd.lower() for d in DANGEROUS)
        if perigoso and not confirmado:
            return {"ok": False, "needs_confirm": True,
                    "message": f"Esse comando pode ser perigoso ({cmd}). Confirma que eu posso rodar? Responda 'sim, pode rodar {cmd}'."}
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            saida = ((r.stdout or "") + (r.stderr or "")).strip()[:800]
            return {"ok": r.returncode == 0, "message": f"Rodei: {cmd}\n{saida}".strip()}
        except Exception as exc:
            return {"ok": False, "error": f"Erro ao rodar comando: {exc}"}
    return {"ok": False, "error": "Ação desconhecida."}
