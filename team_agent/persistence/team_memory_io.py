"""Serialización de la Team Memory.

Un archivo JSON por equipo, en `experiment/memory/team_{nombre}.json`. Es el
único estado que un LLM lee directamente entre sesiones; el resto de la
información vive en `experiment.db`, que es queryable.

Los cuatro equipos arrancan con la memoria vacía (decisions/0004): sembrarla
invalidaría la métrica de aprendizaje iterativo, que es lo que la tesis mide.
"""

from __future__ import annotations

import json
from pathlib import Path

from team_agent.schemas.memory import TeamMemory


def memory_path(team_name: str, experiment_dir: str | Path) -> Path:
    return Path(experiment_dir) / "memory" / f"team_{team_name}.json"


def save_team_memory(memory: TeamMemory, experiment_dir: str | Path) -> Path:
    """Escribe de forma atómica: un fallo a mitad no deja la memoria corrupta."""
    path = memory_path(memory.team_name, experiment_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(memory.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_team_memory(team_name: str, experiment_dir: str | Path) -> TeamMemory:
    """Carga la memoria; si no existe, devuelve una vacía.

    Que falte el archivo es el estado normal de la sesión 1, no un error.
    """
    path = memory_path(team_name, experiment_dir)
    if not path.exists():
        return TeamMemory(team_name=team_name)
    return TeamMemory.model_validate_json(path.read_text(encoding="utf-8"))


# --- El sidecar del cierre de memoria (decisions/0149) ------------------------
#
# Un JSON por sesión y equipo. No es una columna de `sessions`: el esquema
# central aborta con `SchemaDrift` ante una columna nueva, y el patrón del
# repo para persistir lo nuevo es el sidecar (decisions/0119). Es lo que lee
# `analysis/aprendizaje.py` para medir la tasa de admisión de reglas.


def ruta_cierre_memoria(experiment_dir: str | Path, team: str, session_number: int) -> Path:
    return Path(experiment_dir) / "memory" / "v2" / f"{team}_s{session_number:03d}.json"


def guardar_cierre_memoria(experiment_dir: str | Path, team: str, session_number: int,
                           cierre, *, modo_memoria: str, terreno: str | None) -> Path:
    """Escribe de forma atómica qué hizo el cierre con la memoria normativa.

    `cierre` es un `graph.session.CierreMemoria` (se lee por atributo para no
    importar el grafo desde la persistencia). `terreno` es el texto que vio
    quien propone en esa sesión, o `None` si el brazo no lo ve.
    """
    destino = ruta_cierre_memoria(experiment_dir, team, session_number)
    destino.parent.mkdir(parents=True, exist_ok=True)
    datos = {
        "team": team,
        "session": session_number,
        "memory_mode": modo_memoria,
        "terreno": terreno,
        "propuestas": [r.model_dump(mode="json") for r in cierre.propuestas],
        "admitidas": [r.model_dump(mode="json") for r in cierre.admitidas],
        "desalojadas": [{"regla": r.model_dump(mode="json"), "motivo": motivo}
                        for r, motivo in cierre.desalojadas],
        "dormidas_vigentes": cierre.dormidas_vigentes,
        "reglas_en_memoria": cierre.reglas_en_memoria,
    }
    tmp = destino.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(destino)
    return destino


def leer_cierres_memoria(experiment_dir: str | Path, team: str) -> list[dict]:
    """Los sidecars de un equipo, en orden de sesión. Lista vacía si no hay."""
    carpeta = Path(experiment_dir) / "memory" / "v2"
    if not carpeta.exists():
        return []
    cierres = [json.loads(p.read_text(encoding="utf-8"))
               for p in carpeta.glob(f"{team}_s*.json")]
    return sorted(cierres, key=lambda c: c["session"])
