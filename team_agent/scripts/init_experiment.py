"""Crea el árbol de directorios del experimento y aplica el esquema.

Estructura (bibliografía/diagrama-y-especificaciones-team-agent.md §6):

    experiment/
      experiment.db
      strategies/code/{equipo}/     código Python de cada estrategia
      backtests/{strategy_id}/      retornos y operaciones en parquet
      portfolios/{equipo}/          retornos del portfolio por sesión
      memory/                       team_{equipo}.json
      optuna/                       estudios de optimización

Nada de esto se versiona en git: son datos de ejecución (ver .gitignore).

Uso:
    python -m team_agent.scripts.init_experiment [--dir experiment]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from team_agent.config.teams import TEAM_MODEL_ASSIGNMENTS
from team_agent.persistence.db import init_db, table_names

SUBDIRS = ("strategies/code", "backtests", "portfolios", "memory", "optuna")


def init_experiment(experiment_dir: str | Path = "experiment") -> Path:
    root = Path(experiment_dir)
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    for team in TEAM_MODEL_ASSIGNMENTS:
        (root / "strategies" / "code" / team).mkdir(parents=True, exist_ok=True)
        (root / "portfolios" / team).mkdir(parents=True, exist_ok=True)

    conn = init_db(root / "experiment.db")
    tablas = table_names(conn)
    conn.close()
    print(f"Experimento inicializado en {root.resolve()}")
    print(f"  tablas: {', '.join(t for t in tablas if not t.startswith('sqlite'))}")
    print(f"  equipos: {', '.join(TEAM_MODEL_ASSIGNMENTS)}")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="experiment")
    init_experiment(parser.parse_args().dir)


if __name__ == "__main__":
    main()
