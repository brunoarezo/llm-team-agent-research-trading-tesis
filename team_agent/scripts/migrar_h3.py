"""Añade a una base ya existente las columnas que usan los brazos de H3 (decisions/0185).

Las filas anteriores quedan en NULL: esas sesiones no guardaron el costo por tipo de
token, y rellenarlo con cero diría que no costaron nada.

    python -m team_agent.scripts.migrar_h3 experiment-h3-a1 experiment-h3-a2
"""
from __future__ import annotations

import sys
from pathlib import Path

from team_agent.persistence.db import check_schema, connect

COLUMNAS = {
    "session_costs": [
        ("fresh_input_tokens", "INTEGER"), ("cache_creation_tokens", "INTEGER"),
        ("cache_read_tokens", "INTEGER"), ("cost_usd", "REAL"),
    ],
    "sessions": [("asignador", "TEXT DEFAULT 'ninguno'"), ("celdas_asignadas", "TEXT")],
}


def migrar(ruta: Path) -> dict:
    """Agrega lo que falte. Es idempotente. Devuelve la deriva de esquema que quede."""
    with connect(ruta) as c:
        for tabla, columnas in COLUMNAS.items():
            tiene = {r["name"] for r in c.execute(f"PRAGMA table_info({tabla})")}
            if not tiene:
                continue   # la tabla no existe: la crea schema.sql con todo
            for nombre, tipo in columnas:
                if nombre not in tiene:
                    c.execute(f"ALTER TABLE {tabla} ADD COLUMN {nombre} {tipo}")
            if tabla == "sessions":
                # Las sesiones anteriores corrieron sin asignador: es un hecho.
                c.execute("UPDATE sessions SET asignador = 'ninguno' WHERE asignador IS NULL")
        c.commit()
        return check_schema(c)


if __name__ == "__main__":
    for base in sys.argv[1:]:
        ruta = Path(base) / "experiment.db"
        if not ruta.exists():
            print(f"  {base}: no existe, se salta")
            continue
        print(f"  {base}: deriva de esquema restante: {migrar(ruta) or 'ninguna'}")
