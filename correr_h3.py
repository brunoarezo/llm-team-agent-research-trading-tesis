"""Corre los brazos A1 y A2 de H3 hasta tener 30 sesiones limpias cada uno (decisions/0185).

PENSADO PARA CORRER SOLO
    Lo lanza una tarea programada de Windows cada 30 minutos (`programar_h3.ps1`).
    Cada lanzamiento:

    1. Toma el candado. Si otra instancia está viva, sale sin hacer nada.
    2. Comprueba las puertas: el `config_sha` es el de la mesa y el control, y
       PREREG-H3 está congelado (su hash coincide y está commiteado).
    3. Elige el brazo con menos sesiones limpias (A2 si empatan, para que
       nunca quede atrás el brazo del tratamiento).
    4. Prueba la cuota con una llamada mínima al CLI. Si no hay, anota
       "esperando cuota" y sale: la tarea programada vuelve a intentar en 30 min.
    5. Corre la sesión con un vigía: si el log no se mueve en 30 min, mata el
       árbol de procesos (los cuelgues del CLI, ver la memoria del proyecto).
    6. Si la sesión salió limpia, sigue con la próxima. Si no, vuelve a probar
       la cuota: sin cuota, sale y espera; con cuota, cuenta un fallo. Dos fallos
       seguidos con cuota disponible frenan todo y dejan una ALERTA: algo está
       roto y seguir solo quemaría cuota.

    Todo queda en `experiment-h3-estado/`: `estado.json` (lo último que pasó y los
    conteos) y `driver.log` (el historial).

QUÉ ES UNA SESIÓN LIMPIA
    El criterio del control (`correr_ablation.sh`): ideas > 0 y
    ideas − procesadas − aprobadas ≤ 2, cerrada, con el `config_sha` esperado, la
    memoria v2 y el asignador del brazo, y numerada después de la 420.

    python correr_h3.py              # una pasada completa (lo que hace la tarea)
    python correr_h3.py --estado     # solo muestra los conteos
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ_MAIN = Path(__file__).resolve().parent
ESTADO = RAIZ_MAIN / "experiment-h3-estado"
AQUI = Path(__file__).resolve().parent
PYTHON = AQUI / ".venv" / "Scripts" / "python.exe"

SHA_ESPERADO = "9cb19fea3ab546bc481ba391bb355cab37a52d65709955b27d4633e7e8704499"
ULTIMA_DEL_CONTROL = 420
OBJETIVO = 20
VIGIA_MIN = 30
MAX_FALLOS_CON_CUOTA = 2
PREREG = AQUI / "preregistration" / "PREREG-H3.md"
PREREG_SHA = AQUI / "preregistration" / "PREREG-H3.sha256"

BRAZOS = {
    "A1": {"dir": RAIZ_MAIN / "experiment-h3-a1", "asignador": "ninguno"},
    "A2": {"dir": RAIZ_MAIN / "experiment-h3-a2", "asignador": "thompson"},
}
# La tarea programada lanza el driver con pythonw (sin consola). Sin esta bandera,
# cada proceso hijo abriría su propia ventana de consola cada 30 minutos.
SIN_VENTANA = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CUOTA = re.compile(r"usage limit|rate limit|quota|limit reached|out of credits|hit your limit",
                    re.I)


# ---------------------------------------------------------------- registro
def _ahora() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    ESTADO.mkdir(parents=True, exist_ok=True)
    linea = f"{_ahora()} {msg}"
    print(linea, flush=True)
    with open(ESTADO / "driver.log", "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def guardar_estado(**kw) -> None:
    ESTADO.mkdir(parents=True, exist_ok=True)
    previo = {}
    if (ESTADO / "estado.json").exists():
        previo = json.loads((ESTADO / "estado.json").read_text(encoding="utf-8"))
    previo.update(kw, actualizado=_ahora())
    (ESTADO / "estado.json").write_text(json.dumps(previo, indent=2, ensure_ascii=False),
                                        encoding="utf-8")


# ---------------------------------------------------------------- conteos
def es_limpia(fila: dict, aprobadas: int) -> bool:
    ideas = fila["n_ideas_generated"] or 0
    proc = ((fila["dropped_at_coder"] or 0) + (fila["dropped_at_optimizer"] or 0)
            + (fila["dropped_at_gates"] or 0))
    return (fila["finished_at"] is not None and ideas > 0 and ideas - proc - aprobadas <= 2)


def sesiones_del_brazo(directorio: Path, asignador: str) -> list[dict]:
    """Las sesiones del brazo posteriores a la siembra, con su marca de limpia."""
    ruta = directorio / "experiment.db"
    if not ruta.exists():
        return []
    c = sqlite3.connect(f"file:{ruta}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    filas = [dict(r) for r in c.execute(
        "SELECT session_num, finished_at, n_ideas_generated, dropped_at_coder,"
        " dropped_at_optimizer, dropped_at_gates, config_sha, memory_mode, asignador"
        " FROM sessions WHERE team='claude-cli' AND session_num > ? ORDER BY session_num",
        (ULTIMA_DEL_CONTROL,))]
    for f in filas:
        apr = c.execute("SELECT count(*) FROM strategies WHERE team='claude-cli'"
                        " AND session_num=? AND status='ACTIVE'",
                        (f["session_num"],)).fetchone()[0]
        f["aprobadas"] = apr
        f["limpia"] = (es_limpia(f, apr) and f["config_sha"] == SHA_ESPERADO
                       and f["memory_mode"] == "v2" and f["asignador"] == asignador)
    c.close()
    return filas


def conteos() -> dict[str, int]:
    return {b: sum(f["limpia"] for f in sesiones_del_brazo(v["dir"], v["asignador"]))
            for b, v in BRAZOS.items()}


def elegir_brazo(n: dict[str, int]) -> str | None:
    """El brazo con menos sesiones limpias; A2 si empatan. None si ya están completos."""
    pendientes = {b: k for b, k in n.items() if k < OBJETIVO}
    if not pendientes:
        return None
    return min(pendientes, key=lambda b: (pendientes[b], 0 if b == "A2" else 1))


# ---------------------------------------------------------------- puertas
def puertas() -> list[str]:
    """Lo que impide correr sesiones reales. Vacía si todo está en orden."""
    problemas = []
    r = subprocess.run([str(PYTHON), "-c", "from team_agent.config.preregistration import "
                        "config_sha; print(config_sha())"], capture_output=True, text=True,
                       cwd=AQUI, creationflags=SIN_VENTANA)
    if r.stdout.strip() != SHA_ESPERADO:
        problemas.append(f"config_sha {r.stdout.strip()[:8]} != {SHA_ESPERADO[:8]}")
    if not PREREG.exists() or not PREREG_SHA.exists():
        problemas.append("PREREG-H3 no está congelado")
    else:
        sha = hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if sha != PREREG_SHA.read_text(encoding="utf-8").split()[0]:
            problemas.append("PREREG-H3 cambió después de congelarse")
        enviados = subprocess.run(["git", "ls-files", "--error-unmatch", str(PREREG),
                                   str(PREREG_SHA)], capture_output=True, cwd=AQUI,
                                  creationflags=SIN_VENTANA)
        if enviados.returncode != 0:
            problemas.append("PREREG-H3 no está commiteado")
    for b, v in BRAZOS.items():
        if not (v["dir"] / "manifiesto_h3.json").exists():
            problemas.append(f"{b}: falta {v['dir']} (correr preparar_h3.py)")
    return problemas


def hay_cuota() -> tuple[bool, str]:
    """Una llamada mínima. Distingue la cuota agotada de cualquier otro error."""
    import shutil

    exe = shutil.which("claude")
    if not exe:
        return False, "no hay binario claude en el PATH"
    try:
        r = subprocess.run([exe, "-p", "--model", "claude-sonnet-5", "--output-format", "json",
                            "--allowed-tools", ""], input="Respondé solo: ok",
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=180, creationflags=SIN_VENTANA)
    except subprocess.TimeoutExpired:
        return False, "la prueba de cuota no respondió en 180 s"
    texto = (r.stdout or "") + (r.stderr or "")
    if _CUOTA.search(texto):
        return False, texto.strip()[:200]
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return False, f"respuesta ilegible: {texto.strip()[:200]}"
    if d.get("is_error"):
        return False, str(d.get("result"))[:200]
    return True, "ok"


# ---------------------------------------------------------------- una sesión
def _matar_arbol(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True,
                   creationflags=SIN_VENTANA)


def correr_sesion(brazo: str) -> int:
    v = BRAZOS[brazo]
    registro = v["dir"] / "logs" / "h3.log"
    registro.parent.mkdir(parents=True, exist_ok=True)
    salida = v["dir"] / "logs" / "salida.txt"
    cmd = [str(PYTHON), "-u", "run_piloto_claude.py", "--ideas", "20", "--memoria", "v2",
           "--asignador", v["asignador"], "--experiment-dir", str(v["dir"]),
           "--log", str(registro)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(salida, "a", encoding="utf-8") as out:
        out.write(f"\n===== {_ahora()} {brazo} =====\n")
        out.flush()
        p = subprocess.Popen(cmd, cwd=AQUI, stdout=out, stderr=subprocess.STDOUT, env=env,
                             creationflags=SIN_VENTANA)
        while p.poll() is None:
            time.sleep(60)
            movido = max((f.stat().st_mtime for f in (registro, salida) if f.exists()),
                         default=time.time())
            if time.time() - movido > VIGIA_MIN * 60:
                log(f"{brazo}: el log no se mueve hace {VIGIA_MIN} min; se mata la sesión")
                _matar_arbol(p.pid)
                p.wait()
                return -1
    return p.returncode


# ---------------------------------------------------------------- candado
def _vivo(pid: int) -> bool:
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                       text=True, creationflags=SIN_VENTANA)
    return str(pid) in r.stdout


def tomar_candado() -> bool:
    ESTADO.mkdir(parents=True, exist_ok=True)
    candado = ESTADO / "driver.lock"
    if candado.exists():
        try:
            pid = int(candado.read_text().strip())
        except ValueError:
            pid = -1
        if pid > 0 and _vivo(pid):
            return False
    candado.write_text(str(os.getpid()))
    return True


def soltar_candado() -> None:
    candado = ESTADO / "driver.lock"
    if candado.exists() and candado.read_text().strip() == str(os.getpid()):
        candado.unlink()


# ---------------------------------------------------------------- bucle
def pasada() -> int:
    if (ESTADO / "ALERTA.txt").exists():
        log("hay una ALERTA sin resolver: no se corre nada (borrar ALERTA.txt para seguir)")
        return 2
    problemas = puertas()
    if problemas:
        guardar_estado(fase="puertas cerradas", problemas=problemas)
        log("puertas cerradas: " + "; ".join(problemas))
        return 2
    fallos = 0
    while True:
        n = conteos()
        brazo = elegir_brazo(n)
        guardar_estado(conteos=n)
        if brazo is None:
            guardar_estado(fase="COMPLETO")
            log(f"COMPLETO: {n}")
            return 0
        ok, detalle = hay_cuota()
        if not ok:
            guardar_estado(fase="esperando cuota", detalle=detalle)
            log(f"sin cuota ({detalle[:80]}); la tarea programada reintenta")
            return 0
        antes = n[brazo]
        guardar_estado(fase=f"corriendo {brazo}", desde=_ahora())
        log(f"{brazo}: sesión nueva (limpias {n})")
        rc = correr_sesion(brazo)
        despues = conteos()[brazo]
        if despues > antes:
            fallos = 0
            log(f"{brazo}: sesión limpia (rc={rc}); limpias {despues}/{OBJETIVO}")
            continue
        ok, detalle = hay_cuota()
        if not ok:
            guardar_estado(fase="esperando cuota", detalle=detalle)
            log(f"{brazo}: sesión no limpia por la cuota ({detalle[:80]}); se retoma después")
            return 0
        fallos += 1
        log(f"{brazo}: sesión no limpia con cuota disponible (rc={rc}); fallo {fallos}")
        if fallos >= MAX_FALLOS_CON_CUOTA:
            (ESTADO / "ALERTA.txt").write_text(
                f"{_ahora()}: {fallos} sesiones seguidas no limpias con cuota disponible. "
                "Revisar logs/salida.txt del brazo antes de borrar este archivo.\n",
                encoding="utf-8")
            guardar_estado(fase="ALERTA")
            log("ALERTA: se frena todo")
            return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estado", action="store_true", help="solo mostrar los conteos")
    a = ap.parse_args()
    if a.estado:
        for b, v in BRAZOS.items():
            filas = sesiones_del_brazo(v["dir"], v["asignador"])
            print(f"{b}: {sum(f['limpia'] for f in filas)} limpias de {len(filas)} sesiones; "
                  f"aprobadas {sum(f['aprobadas'] for f in filas if f['limpia'])}")
        return 0
    if not tomar_candado():
        return 0
    try:
        return pasada()
    except Exception as exc:  # noqa: BLE001 — que quede escrito, no solo en la consola
        log(f"el driver reventó: {type(exc).__name__}: {exc}")
        guardar_estado(fase="error del driver", detalle=str(exc)[:300])
        return 3
    finally:
        soltar_candado()


if __name__ == "__main__":
    sys.exit(main())
