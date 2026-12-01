"""Añade `sessions.memory_mode` a una base ya existente (decisions/0078).

Las sesiones anteriores a la migración corrieron todas con la memoria completa,
así que se rellenan con `'completa'`. Eso es un hecho, no una suposición: el
modo no existía y no había forma de apagarla.

    python -m team_agent.scripts.migrar_memory_mode experiment experiment-claude
"""
import sys
from pathlib import Path

from team_agent.persistence.db import check_schema, connect

for base in sys.argv[1:] or ["experiment", "experiment-claude"]:
    ruta = Path(base) / "experiment.db"
    if not ruta.exists():
        print(f"  {base}: no existe, se salta")
        continue
    with connect(ruta) as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(sessions)")}
        if "memory_mode" in cols:
            print(f"  {base}: ya migrada")
        else:
            c.execute("ALTER TABLE sessions ADD COLUMN memory_mode TEXT")
            n = c.execute(
                "UPDATE sessions SET memory_mode = 'completa'"
                " WHERE memory_mode IS NULL").rowcount
            c.commit()
            print(f"  {base}: columna añadida, {n} sesiones marcadas 'completa'")
        falta = check_schema(c)
        print(f"    deriva de esquema restante: {falta or 'ninguna'}")
