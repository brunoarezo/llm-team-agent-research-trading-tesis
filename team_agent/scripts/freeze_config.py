"""Congela la configuración del experimento y la deja auditable.

Fuente: decisions/0006 y decisions/0017.

QUÉ HACE
    Escribe `preregistration/frozen.json` con los valores decisivos, su
    SHA-256, la fecha y el commit de git. A partir de ese momento:

    · `.claude/hooks/protect_prereg.py` bloquea las ediciones a los archivos
      congelados, porque la existencia de ese archivo es lo que lo activa.
    · Cada corrida verifica que el hash actual coincide, y aborta si no.

DESCONGELAR ES DELIBERADO Y VISIBLE
    Se hace borrando `preregistration/frozen.json`, lo que queda registrado en
    git. Cambiar un umbral congelado exige además una ADR nueva y **re-correr
    los 4 equipos desde la sesión 1**, nunca parcialmente: mezclar resultados
    de dos configuraciones distintas es exactamente lo que el pre-registro
    existe para impedir.

Uso:
    python -m team_agent.scripts.freeze_config          # congela
    python -m team_agent.scripts.freeze_config --check  # verifica sin escribir
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from team_agent.config.preregistration import config_sha, decision_relevant_config

FROZEN_PATH = Path(__file__).resolve().parents[2] / "preregistration" / "frozen.json"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, cwd=FROZEN_PATH.parents[1],
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None  # repositorio sin commits todavía


def is_frozen() -> bool:
    return FROZEN_PATH.exists()


def frozen_sha() -> str | None:
    if not is_frozen():
        return None
    return json.loads(FROZEN_PATH.read_text(encoding="utf-8"))["sha256"]


def verify() -> tuple[bool, str]:
    """Comprueba que la configuración actual coincide con la congelada."""
    if not is_frozen():
        return True, "sin congelar: cualquier configuración es válida"
    actual, expected = config_sha(), frozen_sha()
    if actual == expected:
        return True, f"coincide con el pre-registro ({actual[:12]}...)"
    return False, (
        f"la configuración NO coincide con el pre-registro.\n"
        f"  congelada: {expected}\n"
        f"  actual   : {actual}\n"
        f"Cambiarla exige una ADR nueva y re-correr los 4 equipos desde la sesión 1."
    )


def freeze() -> Path:
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sha256": config_sha(),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "values": decision_relevant_config(),
    }
    FROZEN_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return FROZEN_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verifica sin escribir")
    args = parser.parse_args()

    if args.check:
        ok, message = verify()
        print(("OK: " if ok else "ERROR: ") + message)
        raise SystemExit(0 if ok else 1)

    if is_frozen():
        ok, message = verify()
        print(("Ya congelado y " if ok else "Ya congelado pero ") + message)
        raise SystemExit(0 if ok else 1)

    path = freeze()
    print(f"Configuración congelada en {path}\n  sha256: {config_sha()}")


if __name__ == "__main__":
    main()
