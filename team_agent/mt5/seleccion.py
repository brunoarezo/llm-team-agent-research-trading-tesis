"""Qué estrategias entran al port a MQL5.

Fuente: decisions/0059.

"Ya pasaron la validación" es `strategies.status = 'ACTIVE'`, y la lista sale de
la base cada vez. Una lista escrita a mano se desincroniza en cuanto se aprueba
o se veta una más, y el desajuste no daría ningún error: simplemente se portaría
la estrategia equivocada.

LOS PARES QUEDAN FUERA
    Portar dos patas con nocional 50/50 y la semántica de `OppositeEntryMode`
    es un problema distinto, y ninguna de las aprobadas lo es. El filtro es
    mecánico y no un recordatorio en un comentario: `incluir_pares=True` los
    devuelve cuando llegue el momento.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from team_agent.data.market_data import TIMEFRAMES


@dataclass(frozen=True)
class Aprobada:
    id: str
    nombre: str
    symbol: str
    timeframe: str
    params: dict
    code_file: Path
    team: str
    session_num: int

    @property
    def es_par(self) -> bool:
        return "-" in self.symbol

    @property
    def nombre_ea(self) -> str:
        """Identificador válido para MetaEditor, derivado del id.

        Los nombres de las estrategias llevan acentos, paréntesis y guiones
        largos; MQL5 no compila un archivo con eso en el nombre de la clase.
        """
        limpio = re.sub(r"[^0-9A-Za-z_]", "_", self.id)
        return limpio if limpio[0].isalpha() or limpio[0] == "_" else f"EA_{limpio}"


def aprobadas(
    conn: sqlite3.Connection,
    raiz_experimento: Path,
    *,
    incluir_pares: bool = False,
) -> list[Aprobada]:
    """Las estrategias aprobadas, listas para portar."""
    filas = conn.execute(
        "SELECT id, name, symbol, timeframe, best_params, code_file, team, session_num "
        "FROM strategies WHERE status = 'ACTIVE' ORDER BY id"
    ).fetchall()

    salida = []
    for fila in filas:
        estrategia = Aprobada(
            id=fila["id"],
            nombre=fila["name"],
            symbol=fila["symbol"],
            timeframe=fila["timeframe"],
            params=_params(fila["best_params"], fila["id"]),
            code_file=_ruta(fila["code_file"], raiz_experimento),
            team=fila["team"],
            session_num=fila["session_num"],
        )
        if fila["timeframe"] not in TIMEFRAMES:
            raise ValueError(
                f"{fila['id']}: timeframe {fila['timeframe']!r} no soportado, "
                f"usar {TIMEFRAMES}"
            )
        if estrategia.es_par and not incluir_pares:
            continue
        salida.append(estrategia)
    return salida


def _params(crudo: str | None, id_estrategia: str) -> dict:
    """Sin parámetros no hay port posible: se falla ruidosamente.

    Portar con los parámetros equivocados produce un EA que compila, corre y da
    otros números, y el bucle de iteración lo perseguiría como si fuese un
    defecto de traducción.
    """
    if not crudo:
        raise ValueError(f"{id_estrategia}: best_params está vacío en la base")
    try:
        valores = json.loads(crudo)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{id_estrategia}: best_params no es JSON válido ({exc})") from None
    if not isinstance(valores, dict) or not valores:
        raise ValueError(f"{id_estrategia}: best_params no trae ningún parámetro")
    return valores


def _ruta(code_file: str, raiz: Path) -> Path:
    """La base guarda separadores de Windows; Path no los traduce en POSIX."""
    return Path(raiz) / Path(code_file.replace("\\", "/"))
