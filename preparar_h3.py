"""Prepara el directorio de un brazo de H3 como copia del control (decisions/0185).

Cada brazo (A1, A2) corre sobre su propia copia de `experiment-claude` hecha después
de la sesión 420: así su mapa de celdas es "control 1-420 + lo propio", lo mismo que
veía la mesa (control hasta S0 = 416 + lo suyo), sin código nuevo.

QUÉ SE COPIA
    - `experiment.db`, con la API de respaldo de SQLite (copia consistente aunque
      haya un WAL abierto), y después se migra con `migrar_h3`.
    - `memory/` entera: la memoria del equipo y los sidecars v2.
    - `strategies/`: el código de las estrategias.
    - De `backtests/`, solo la serie fuera de muestra de las ACTIVE: el paso de
      cartera la necesita para que el orquestador vea la misma cartera que vería el
      control. El resto de `backtests/` son gigas que la sesión no relee.

QUÉ NO SE COPIA
    `portfolio/`, `seguimiento/` y `logs/`: son salidas, no entradas de la sesión.

Deja `manifiesto_h3.json` con la última sesión del control copiada y el sha256 de
la base copiada, que va al pre-registro.

    python preparar_h3.py ../Tesis-TeamAgentIA/experiment-claude ../Tesis-TeamAgentIA/experiment-h3-a1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from team_agent.scripts.migrar_h3 import migrar

EQUIPO = "claude-cli"


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def preparar(origen: Path, destino: Path, ultima_esperada: int | None = None) -> dict:
    if destino.exists():
        raise SystemExit(f"{destino} ya existe: no se pisa un brazo (borrarlo a mano si es humo)")
    fuente = sqlite3.connect(f"file:{origen / 'experiment.db'}?mode=ro", uri=True)
    ultima = fuente.execute(
        "SELECT MAX(session_num) FROM sessions WHERE team=?", (EQUIPO,)).fetchone()[0]
    if ultima_esperada is not None and ultima != ultima_esperada:
        raise SystemExit(f"el control tiene {ultima} sesiones, se esperaban {ultima_esperada}")
    # Solo importa la última: las viejas sin cerrar (7, 111, 291, 349) son cortes ya
    # conocidos, y sus ideas están en la base igual.
    abierta = fuente.execute(
        "SELECT 1 FROM sessions WHERE team=? AND session_num=? AND finished_at IS NULL",
        (EQUIPO, ultima)).fetchone()
    if abierta:
        raise SystemExit(f"la sesión {ultima} del control está sin cerrar: cerrarla antes")

    destino.mkdir(parents=True)
    copia = sqlite3.connect(destino / "experiment.db")
    fuente.backup(copia)
    copia.close()
    activas = [r[0] for r in fuente.execute(
        "SELECT b.returns_file FROM backtest_results b JOIN strategies s ON s.id = b.strategy_id"
        " WHERE b.phase = 'outsample' AND s.status = 'ACTIVE' AND b.returns_file IS NOT NULL")]
    fuente.close()

    for carpeta in ("memory", "strategies"):
        if (origen / carpeta).exists():
            shutil.copytree(origen / carpeta, destino / carpeta)
    copiadas = 0
    for rel in activas:
        rel = rel.replace("\\", "/")
        src = origen / rel
        if src.exists():
            (destino / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, destino / rel)
            copiadas += 1

    deriva = migrar(destino / "experiment.db")
    if deriva:
        raise SystemExit(f"deriva de esquema tras migrar: {deriva}")
    manifiesto = {
        "origen": str(origen.resolve()), "destino": str(destino.resolve()),
        "ultima_sesion_del_control": ultima, "series_activas_copiadas": copiadas,
        "series_activas_en_la_base": len(activas),
        "sha256_base_copiada": _sha256(destino / "experiment.db"),
        "hecho": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (destino / "manifiesto_h3.json").write_text(json.dumps(manifiesto, indent=2), encoding="utf-8")
    return manifiesto


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("origen", type=Path)
    ap.add_argument("destino", type=Path)
    ap.add_argument("--ultima-sesion", type=int, default=420,
                    help="la última sesión que debe tener el control (0185: 420)")
    a = ap.parse_args()
    print(json.dumps(preparar(a.origen, a.destino, a.ultima_sesion), indent=2))
    sys.exit(0)
