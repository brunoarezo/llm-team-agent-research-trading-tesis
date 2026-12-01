"""Verificación anti-alucinación de escrituras.

Fuente: decisions/0008.

EL FALLO QUE PREVIENE
    En el repo preview, un agente reportó haber creado 30 ideas y no escribió
    ninguna; el orquestador confió en el reporte y lanzó trabajo contra
    identificadores inexistentes. El principio que instituyeron después: lo que
    dicen los agentes es informativo, la verdad vive en los archivos.

    Para la tesis no es una molestia operativa sino una amenaza a la validez:
    todo el experimento depende de que los agentes escriban de verdad, y una
    escritura parcial silenciosa corrompe la curva de aprendizaje de un equipo
    **sin dejar rastro en los resultados**.

POR QUÉ SE INVOCA DESDE EL GRAFO Y NO DESDE UN PROMPT
    Un prompt pidiéndole al agente que verifique es precisamente el mecanismo
    que falló: el agente que alucina la escritura también alucina la
    verificación. La comprobación la hace el código, releyendo el disco.

POR QUÉ FALLA DURO Y NO CON UN AVISO
    Un aviso en una corrida desatendida de cientos de sesiones por cuatro
    equipos no lo lee nadie, y el daño es silencioso e irreversible.
"""

from __future__ import annotations

import sqlite3

from team_agent.persistence.db import TABLES


class WriteVerificationError(RuntimeError):
    """Lo que el agente reportó no coincide con lo que hay en disco."""


def row_count(conn: sqlite3.Connection, table: str, **filters) -> int:
    if table not in TABLES:
        raise ValueError(f"Tabla desconocida: {table!r}. Usar {TABLES}.")
    where, params = "", []
    if filters:
        where = " WHERE " + " AND ".join(f"{k} = ?" for k in filters)
        params = list(filters.values())
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}{where}", params).fetchone()["n"])


def snapshot(conn: sqlite3.Connection, **filters) -> dict[str, int]:
    """Conteo de todas las tablas antes de que un agente escriba."""
    return {t: row_count(conn, t, **_applicable(conn, t, filters)) for t in TABLES}


def _applicable(conn: sqlite3.Connection, table: str, filters: dict) -> dict:
    """Descarta los filtros que la tabla no tiene, para poder pasar `team` a todas."""
    columns = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    return {k: v for k, v in filters.items() if k in columns}


def assert_wrote(
    conn: sqlite3.Connection,
    before: dict[str, int],
    table: str,
    expected_delta: int,
    **filters,
) -> None:
    """Comprueba contra el disco que se escribió lo que se dijo.

    `before` es el resultado de `snapshot()` tomado antes de invocar al agente.
    Levanta `WriteVerificationError` si el delta real no coincide.
    """
    if table not in before:
        raise ValueError(f"La instantánea no incluye {table!r}.")

    actual = row_count(conn, table, **_applicable(conn, table, filters))
    delta = actual - before[table]
    if delta == expected_delta:
        return

    raise WriteVerificationError(
        f"Escritura no verificada en {table!r}: se esperaban {expected_delta} filas "
        f"nuevas y hay {delta} ({before[table]} -> {actual}).\n"
        f"El reporte del agente es la memoria del agente; el archivo es la verdad. "
        f"La sesión se detiene: continuar propagaría trabajo sobre datos inexistentes."
    )


def assert_ids_exist(conn: sqlite3.Connection, table: str, ids: list[str]) -> None:
    """Verifica que los identificadores citados por un agente existen de verdad.

    El incidente original combinaba las dos cosas: no escribir, y luego citar
    identificadores inventados.
    """
    if not ids:
        return
    if table not in TABLES:
        raise ValueError(f"Tabla desconocida: {table!r}. Usar {TABLES}.")
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(f"SELECT id FROM {table} WHERE id IN ({placeholders})", ids).fetchall()
    found = {r["id"] for r in rows}
    missing = [i for i in ids if i not in found]
    if missing:
        raise WriteVerificationError(
            f"Identificadores inexistentes en {table!r}: {missing}. "
            f"Fueron citados por un agente pero no están en disco."
        )
