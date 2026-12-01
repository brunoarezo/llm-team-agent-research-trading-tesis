"""Corre una sesión (Orchestrator -> ... -> Portfolio Creator) para un equipo.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, sección 1
(diagrama visual del equipo). Implementación: Mes 3-4 del roadmap.
"""

import argparse


def run_session(team_name: str, session_num: int) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", required=True, choices=["claude", "gpt", "kimi", "mix"])
    parser.add_argument("--session", type=int, required=True)
    args = parser.parse_args()
    run_session(args.team, args.session)
