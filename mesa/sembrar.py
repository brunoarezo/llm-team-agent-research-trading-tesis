"""La semilla de la mesa v2: arranca sabiendo lo que el control sabía en S0.

POR QUÉ (decisions/0151)
    Si la mesa v2 arrancara con la memoria vacía y el control con más de
    doscientas sesiones de reglas, vetos y terreno, la comparación mediría
    sobre todo esa diferencia de punto de partida. Con la semilla, los dos
    brazos ven lo mismo el primer día y divergen después: lo que se mide es qué
    hace cada uno con lo que aprende a partir de ahí.

QUÉ SE COPIA Y QUÉ NO
    - La memoria del control (`team_claude-cli.json`) se copia UNA vez como
      `team_claude-mesa.json`. Si la mesa ya tiene memoria no se toca nada:
      sembrar dos veces pisaría lo que la mesa aprendió desde S0.
    - El mapa de terreno del control NO se copia: se recalcula cada sesión
      desde su base, abierta en SOLO LECTURA como en `mesa/comparar.py`, con
      `hasta_sesion = S0`, y se funde con el de la mesa. Así el aporte del
      control queda congelado en S0 aunque el control siga corriendo. El
      encabezado del bloque nombra S0 como sesión DEL CONTROL, no de la mesa
      (`terreno.OrigenFundido`).

LAS REGLAS SEMBRADAS ARRANCAN DORMIDAS (H7)
    La cobertura de una regla de diseño (`terreno.cobertura_por_ambito`, en
    `graph/session.py`) se mide sobre la base PROPIA del equipo que la lee, en
    la ventana de sus últimas sesiones. En la mesa recién sembrada esa base no
    tiene envíos, así que toda regla heredada del control empieza con cobertura
    cero: es la primera candidata a desalojo cuando el cupo se llene, hasta que
    la mesa vuelva a enviar en su ámbito. Es deliberado —lo que la mesa
    conserva lo tiene que reganar con sus propios envíos— y se documenta en
    decisions/0151.

S0
    La última sesión TERMINADA del control que no corrió en `v2`. Se fija al
    sembrar y queda escrita en `memory/v2/semilla.json`; las sesiones
    siguientes la leen de ahí. Si el control ya tiene sesiones terminadas
    después de S0, su memoria en disco ya no es la de S0 y sembrar se niega.

Uso manual (guion de semilla), desde la raíz del checkout PRINCIPAL —las rutas
de `mesa.config.TERRENO_BASE` y `MEMORIA_BASE_DIR` son relativas a ella—:
    python -m mesa.sembrar [experiment_dir]
"""
from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from mesa.config import DIRECTORIO_POR_DEFECTO, EQUIPO, MEMORIA_BASE_DIR, TERRENO_BASE
from team_agent.agents.terreno import MapaTerreno, mapa_de_terreno
from team_agent.persistence.team_memory_io import (
    load_team_memory, memory_path, save_team_memory)


@dataclass(frozen=True)
class Semilla:
    base_db: str
    team: str
    hasta_sesion: int


def ruta_semilla(experiment_dir) -> Path:
    return Path(experiment_dir) / "memory" / "v2" / "semilla.json"


def leer_semilla(experiment_dir) -> Semilla | None:
    ruta = ruta_semilla(experiment_dir)
    if not ruta.exists():
        return None
    return Semilla(**json.loads(ruta.read_text(encoding="utf-8")))


def _solo_lectura(db) -> sqlite3.Connection:
    """La base del control nunca se escribe desde la mesa.

    `mode=ro` además falla si el archivo no existe, en vez de crear una base
    vacía al lado del control.
    """
    return sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)


def ultima_sesion_v1(conn, team: str) -> int:
    """La última sesión terminada que no corrió en `v2`.

    `memory_mode` NULL cuenta como v1: son las sesiones anteriores a que la
    columna existiera (decisions/0078), que corrieron con la memoria completa.
    """
    fila = conn.execute(
        "SELECT MAX(session_num) FROM sessions WHERE team = ? AND finished_at IS NOT NULL"
        " AND COALESCE(memory_mode, 'completa') <> 'v2'", (team,)).fetchone()
    return int(fila[0] or 0)


def sembrar(experiment_dir, base=TERRENO_BASE, memoria_base_dir=MEMORIA_BASE_DIR,
            equipo: str = EQUIPO) -> Semilla | None:
    """Copia la memoria del control y fija S0. Idempotente.

    Si la mesa ya tiene memoria propia devuelve la semilla registrada, o `None`
    si nunca se sembró (por ejemplo, la carpeta de las sesiones de humo v1).
    No escribe nada si se niega: ni memoria ni `semilla.json`.
    """
    if memory_path(equipo, experiment_dir).exists():
        return leer_semilla(experiment_dir)

    db, team, s0 = base
    if not Path(db).exists():
        raise FileNotFoundError(f"no existe la base del control: {db}")
    origen = memory_path(team, memoria_base_dir)
    if not origen.exists():
        # `load_team_memory` devolvería una vacía: la mesa arrancaría en cero
        # creyendo que arrancó en S0.
        raise FileNotFoundError(f"no existe la memoria del control: {origen}")
    conn = _solo_lectura(db)
    try:
        s0 = ultima_sesion_v1(conn, team) if s0 is None else int(s0)
        posteriores = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE team = ? AND session_num > ?"
            " AND finished_at IS NOT NULL", (team, s0)).fetchone()[0]
    finally:
        conn.close()
    if posteriores:
        raise RuntimeError(
            f"el control ya terminó {posteriores} sesiones después de S0={s0}: su memoria "
            "en disco ya no es la de S0, y sembrar con ella le daría a la mesa más de lo "
            "que el control sabía al arrancar el tramo v2")
    if s0 <= 0:
        # Sin sesiones v1 terminadas no hay punto de partida que compartir:
        # la mesa "sembrada" arrancaría en cero creyendo que arrancó en S0.
        raise RuntimeError(
            f"S0 = 0: el control ({team}) no tiene sesiones v1 terminadas en {db}; no hay "
            "nada que sembrar")

    memoria = load_team_memory(team, memoria_base_dir).model_copy(update={"team_name": equipo})
    # Ruta absoluta: las sesiones siguientes leen la base desde `semilla.json`,
    # y una relativa al cwd del sembrado se perdería al lanzarlas desde otro.
    semilla = Semilla(base_db=str(Path(db).resolve()), team=team, hasta_sesion=s0)
    # La semilla antes que la memoria: la memoria es la marca de "ya sembrado",
    # y un corte entre las dos escrituras no puede dejar una mesa con memoria
    # heredada y sin S0 registrado.
    ruta = ruta_semilla(experiment_dir)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(asdict(semilla), indent=2), encoding="utf-8")
    save_team_memory(memoria, experiment_dir)
    return semilla


def mapa_de_la_semilla(semilla: Semilla) -> MapaTerreno:
    """El mapa del control congelado en S0, leído en solo lectura."""
    conn = _solo_lectura(semilla.base_db)
    try:
        return mapa_de_terreno(conn, semilla.team, hasta_sesion=semilla.hasta_sesion)
    finally:
        conn.close()


if __name__ == "__main__":
    destino = sys.argv[1] if len(sys.argv) > 1 else DIRECTORIO_POR_DEFECTO
    s = sembrar(destino)
    print(f"semilla: {s}" if s else f"{destino} ya tenía memoria propia; no se sembró nada")
