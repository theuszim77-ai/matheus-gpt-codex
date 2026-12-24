"""Logger tecnico: guarda eventos e erros em data/logs."""
import json
import os
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = Path(os.environ.get("LOG_DIR", str(ROOT / "data" / "logs")))
_lock = threading.Lock()


def _append(name, obj):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        line = json.dumps(obj, ensure_ascii=False)
        with _lock:
            with open(LOG_DIR / name, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except OSError:
        pass


def log_event(kind, message="", **detail):
    obj = {"ts": time.time(), "kind": str(kind), "message": str(message or kind)[:500]}
    if detail:
        obj["detail"] = detail
    _append("eventos.log", obj)
    if kind == "erro":
        _append("erros.log", obj)


def log_error(where, exc):
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-1200:]
    log_event("erro", f"{where}: {exc}", traceback=tb)


def tail_errors(n=20):
    p = LOG_DIR / "erros.log"
    try:
        lines = p.read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out
