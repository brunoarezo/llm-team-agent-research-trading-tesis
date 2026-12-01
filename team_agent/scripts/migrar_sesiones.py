"""Reconstruye las sesiones de las corridas que se guardaron todas como la 1.

`run_pilot.py` fijaba `session_num = 1`, así que treinta y siete estrategias de
cinco corridas distintas quedaron con el mismo número (decisions/0040). El dato
no está perdido: `created_at` de cada estrategia tiene la marca de tiempo, y las
corridas están separadas por horas mientras que dentro de una corrida las
estrategias van seguidas.

Se agrupa por hueco temporal. Es una heurística, y por eso deja constancia de
que lo es: las sesiones reconstruidas se marcan en `focus_hint`.

    python -m team_agent.scripts.migrar_sesiones [--aplicar]

Sin `--aplicar` solo enseña lo que haría.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime

from team_agent.persistence.db import connect

# Dos estrategias separadas por más de esto pertenecen a corridas distintas.
# Dentro de una sesión las ideas se procesan en minutos; entre corridas pasan
# horas. Cualquier valor entre ~20 min y varias horas da el mismo corte.
HUECO_ENTRE_SESIONES_MIN = 45


def agrupar(filas) -> list[list]:
    grupos: list[list] = []
    anterior = None
    for f in filas:
        t = datetime.fromisoformat(f["created_at"])
        if anterior is None or (t - anterior).total_seconds() / 60 > HUECO_ENTRE_SESIONES_MIN:
            grupos.append([])
        grupos[-1].append(f)
        anterior = t
    return grupos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="experiment/experiment.db")
    ap.add_argument("--aplicar", action="store_true",
                    help="sin esto solo se muestra lo que se haría")
    a = ap.parse_args()

    conn = connect(a.db)
    equipos = [r[0] for r in conn.execute("SELECT DISTINCT team FROM strategies")]

    for team in equipos:
        filas = conn.execute(
            "SELECT id, created_at, config_sha FROM strategies WHERE team = ? "
            "ORDER BY created_at", (team,)
        ).fetchall()
        grupos = agrupar(filas)
        print(f"\n{team}: {len(filas)} estrategias -> {len(grupos)} sesiones")

        for n, grupo in enumerate(grupos, 1):
            ini = datetime.fromisoformat(grupo[0]["created_at"])
            fin = datetime.fromisoformat(grupo[-1]["created_at"])
            dur = (fin - ini).total_seconds()
            print(f"  sesion {n}: {len(grupo):2d} estrategias  "
                  f"{ini:%Y-%m-%d %H:%M} -> {fin:%H:%M}  ({dur / 60:.0f} min)")

            if not a.aplicar:
                continue

            conn.execute(
                """INSERT INTO sessions (id, team, session_num, started_at,
                   finished_at, duration_seconds, focus_hint, models,
                   n_ideas_generated, n_approved, config_sha)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    f"{team}_s{n:03d}_{uuid.uuid4().hex[:6]}", team, n,
                    grupo[0]["created_at"], grupo[-1]["created_at"], dur,
                    # Deja constancia de que no es un registro de la corrida
                    # sino una reconstruccion posterior.
                    "[RECONSTRUIDA a partir de marcas de tiempo, no registrada "
                    "en su momento]",
                    json.dumps({}), len(grupo),
                    conn.execute(
                        "SELECT COUNT(*) FROM strategies WHERE team=? AND status='ACTIVE' "
                        "AND created_at BETWEEN ? AND ?",
                        (team, grupo[0]["created_at"], grupo[-1]["created_at"]),
                    ).fetchone()[0],
                    grupo[0]["config_sha"],
                ),
            )
            for f in grupo:
                conn.execute("UPDATE strategies SET session_num=? WHERE id=?", (n, f["id"]))
                conn.execute(
                    "UPDATE ideas SET session_num=? WHERE strategy_id=?", (n, f["id"]))

    if a.aplicar:
        conn.commit()
        print("\nAplicado.")
    else:
        print("\n(simulacion; usa --aplicar para escribir)")


if __name__ == "__main__":
    main()
