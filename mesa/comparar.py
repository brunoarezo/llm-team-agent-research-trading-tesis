"""Control (equipo rígido) contra mesa: tasa de aprobación por sesión.

Métrica primaria de decisions/0086 y 0090. Abre las dos bases en solo lectura.
No decide nada: imprime la comparación y deja al pre-registro fijar el N.

ADVERTENCIA: los dos modos de conteo NO son numéricamente comparables entre sí.
El modo por defecto suma el resumen de la sesión (`sessions.n_approved`); con
`--solo-nucleo` se cuentan las ideas (`ideas.status`). En la base del control,
sobre las mismas 278 sesiones terminadas, hay 247 ideas APPROVED contra 236 en
el resumen de sesión. Nunca se cita un p de Fisher de un modo junto a uno del
otro: `main` imprime la base de conteo en la primera línea para que no se pierda.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from scipy.stats import fisher_exact

from team_agent.config.universe import NUCLEO


def sesiones(conn, team: str, config_sha: str | None = None,
             memory_mode: str | None = None) -> list[tuple[int, int, int]]:
    sql = ("SELECT session_num, n_ideas_generated, n_approved FROM sessions "
           "WHERE team=? AND finished_at IS NOT NULL AND n_ideas_generated > 0")
    args: list = [team]
    if config_sha:
        sql += " AND config_sha=?"
        args.append(config_sha)
    if memory_mode:
        # Las sesiones anteriores a la columna (decisions/0078) corrieron con la
        # memoria completa: NULL cuenta como `completa`. Sin el filtro, una
        # comparación mezclaría brazos v1 y v2 a igual `config_sha` (decisions/0152).
        sql += " AND COALESCE(memory_mode, 'completa')=?"
        args.append(memory_mode)
    return [(int(n), int(i or 0), int(a or 0)) for n, i, a in conn.execute(sql + " ORDER BY session_num", args)]


def tokens_de(conn, team: str, numeros: list[int]) -> int:
    """`input_tokens` sumados de esas sesiones; 0 si la base no tiene la columna."""
    columnas = {f[1] for f in conn.execute("PRAGMA table_info(sessions)")}
    if "input_tokens" not in columnas or not numeros:
        return 0
    marcas = ",".join("?" * len(numeros))
    fila = conn.execute(f"SELECT COALESCE(SUM(input_tokens), 0) FROM sessions "
                        f"WHERE team=? AND session_num IN ({marcas})", [team, *numeros]).fetchone()
    return int(fila[0] or 0)


def _brazo_del_nucleo(nombre: str, conn, team: str, sha: str | None,
                      memory_mode: str | None = None) -> Brazo:
    """Como `_brazo`, pero contando ideas y no el resumen de la sesión.

    Solo entran las ideas cuyos instrumentos son TODOS del núcleo (decisions/0131):
    la ampliación no tiene control todavía. Una idea sin `instruments` en el
    payload es anterior a la ampliación y cuenta como núcleo; un payload que no
    es JSON o no es un objeto se trata igual (no hay de qué excluirla).

    Las ideas PENDING también cuentan en el denominador (25 en la base del
    control): el modo por defecto también las incluye en `n_ideas_generated`,
    de modo que ambos brazos comparten esa convención.
    """
    numeros = [n for n, _, _ in sesiones(conn, team, sha, memory_mode)]
    ideas = aprobadas = 0
    if numeros:
        marcas = ",".join("?" * len(numeros))
        filas = conn.execute(
            f"SELECT status, payload FROM ideas WHERE team=? AND session_num IN ({marcas})",
            [team, *numeros])
        for status, payload in filas:
            try:
                instrumentos = (json.loads(payload).get("instruments") if payload else None) or []
            except (ValueError, AttributeError):
                instrumentos = []
            if all(s in NUCLEO for s in instrumentos):
                ideas += 1
                aprobadas += status == "APPROVED"
    return Brazo(nombre, len(numeros), ideas, aprobadas)


@dataclass(frozen=True)
class Brazo:
    nombre: str
    sesiones: int
    ideas: int
    aprobadas: int
    tokens: int = 0          # sessions.input_tokens sumados (con caché, como el control)

    @property
    def tasa(self) -> float:
        return self.aprobadas / self.ideas if self.ideas else 0.0

    @property
    def aprobadas_por_millon_de_tokens(self) -> float | None:
        """Secundaria (decisions/0159). None si no hay tokens registrados."""
        return self.aprobadas * 1_000_000 / self.tokens if self.tokens else None


@dataclass(frozen=True)
class Comparacion:
    control: Brazo
    mesa: Brazo
    fisher_p: float
    razon_de_momios: float


def _brazo(nombre, filas) -> Brazo:
    return Brazo(nombre, len(filas), sum(f[1] for f in filas), sum(f[2] for f in filas))


def comparar(db_control, db_mesa, sha: str | None = None, solo_nucleo: bool = False,
             memory_mode: str | None = None) -> Comparacion:
    c = sqlite3.connect(f"file:{Path(db_control)}?mode=ro", uri=True)
    m = sqlite3.connect(f"file:{Path(db_mesa)}?mode=ro", uri=True)
    try:
        if solo_nucleo:
            control = _brazo_del_nucleo("control", c, "claude-cli", sha, memory_mode)
            mesa = _brazo_del_nucleo("mesa", m, "claude-mesa", sha, memory_mode)
        else:
            control = _brazo("control", sesiones(c, "claude-cli", sha, memory_mode))
            mesa = _brazo("mesa", sesiones(m, "claude-mesa", sha, memory_mode))
        # Mismas sesiones que la primaria (y los mismos filtros: si la Parte B
        # añadió `memory_mode` a `sesiones`, se pasa aquí igual).
        numeros_c = [n for n, _, _ in sesiones(c, "claude-cli", sha, memory_mode)]
        numeros_m = [n for n, _, _ in sesiones(m, "claude-mesa", sha, memory_mode)]
        control = replace(control, tokens=tokens_de(c, "claude-cli", numeros_c))
        mesa = replace(mesa, tokens=tokens_de(m, "claude-mesa", numeros_m))
        tabla = [[mesa.aprobadas, mesa.ideas - mesa.aprobadas],
                 [control.aprobadas, control.ideas - control.aprobadas]]
        odds, p = fisher_exact(tabla)
        return Comparacion(control, mesa, float(p), float(odds))
    finally:
        c.close()
        m.close()


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    solo_nucleo = "--solo-nucleo" in argv
    argv = [x for x in argv if x != "--solo-nucleo"]
    memoria = next((x.split("=", 1)[1] for x in argv if x.startswith("--memoria=")), None)
    argv = [x for x in argv if not x.startswith("--memoria=")]
    desconocidas = [x for x in argv if x.startswith("--")]
    if desconocidas:
        print(f"opción desconocida: {desconocidas[0]}")
        return 2
    if len(argv) < 2:
        print("uso: python -m mesa.comparar <db_control> <db_mesa> [config_sha] [--solo-nucleo] [--memoria=MODO]")
        return 2
    r = comparar(argv[0], argv[1], argv[2] if len(argv) > 2 else None, solo_nucleo=solo_nucleo,
                memory_mode=memoria)
    print("base: ideas (ideas.status), solo núcleo" if solo_nucleo
          else "base: resumen de sesión (sessions.n_approved)")
    if memoria:
        print(f"brazo de memoria: {memoria}")
    for b in (r.control, r.mesa):
        print(f"{b.nombre:8s} sesiones {b.sesiones:4d} | ideas {b.ideas:5d} | aprobadas {b.aprobadas:4d} "
              f"| tasa {b.tasa:6.2%}")
    print(f"Fisher p = {r.fisher_p:.4f} | razón de momios = {r.razon_de_momios:.2f}")

    def _pm(b):
        v = b.aprobadas_por_millon_de_tokens
        return "n/d" if v is None else f"{v:.2f}"
    print(f"secundaria: aprobadas por millón de tokens de entrada | control {_pm(r.control)} "
          f"| mesa {_pm(r.mesa)}")
    print("  (el usage del CLI de la mesa puede no incluir los subagentes: "
          "ver mesa_sessions.tokens_subagentes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
