"""Conexión y esquema de experiment.db.

El esquema vive en `schema.sql`. Fuente: decisions/0003 (SQLite frente a JSONL)
y decisions/0017 (estampado de config_sha).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_PATH = Path(__file__).parent / "schema.sql"

TABLES = (
    "sessions",
    "session_costs",
    "ideas",
    "strategies",
    "validation_reports",
    "backtest_results",
    "portfolio_sessions",
)


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Abre la base con las opciones que el experimento necesita."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Las ideas de una sesion se procesan en paralelo y comparten la conexion.
    # SQLite la rechazaria desde otro hilo con `check_same_thread`; la exclusion
    # la garantiza el candado de SessionStore, que serializa toda escritura.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # Sin esto SQLite ignora silenciosamente las claves foráneas.
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL: varios lectores concurrentes sin bloquear al escritor.
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


class SchemaDrift(RuntimeError):
    """La base existe pero su esquema no es el del archivo."""


def _columnas(conn: sqlite3.Connection, tabla: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({tabla})")}


def _columnas_declaradas(tabla: str) -> set[str]:
    """Columnas que `schema.sql` declara para una tabla."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    inicio = sql.index(f"CREATE TABLE IF NOT EXISTS {tabla} (")
    fin = sql.index(chr(10) + ");", inicio)
    cuerpo = sql[sql.index("(", inicio) + 1 : fin]
    nombres = set()
    for linea in cuerpo.splitlines():
        linea = linea.split("--")[0].strip()
        if linea and not linea.startswith(("PRIMARY", "FOREIGN", "UNIQUE", "CHECK")):
            nombres.add(linea.split()[0])
    return nombres


def check_schema(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """Columnas declaradas que faltan en la base, por tabla.

    Existe por un fallo real: `CREATE TABLE IF NOT EXISTS` **no toca una tabla
    que ya existe**. Una base creada con una versión anterior del esquema
    sobrevive intacta a `apply_schema`, y el error solo aparece al intentar
    insertar — a mitad de una corrida de horas, con el `INSERT` fallando por
    una columna que el código da por sentada.

    Es silencioso en el peor sentido: la base parece estar al día.
    """
    faltantes = {}
    presentes = set(table_names(conn))
    for tabla in TABLES:
        if tabla not in presentes:
            continue
        diff = _columnas_declaradas(tabla) - _columnas(conn, tabla)
        if diff:
            faltantes[tabla] = diff
    return faltantes


def apply_schema(conn: sqlite3.Connection, *, strict: bool = True) -> None:
    """Crea lo que falte y **aborta si lo que ya existe quedó desfasado**.

    Falla en vez de migrar automáticamente: una migración silenciosa sobre la
    base de un experimento en curso dejaría filas de dos esquemas distintos
    sin marca de cuál es cuál, que es exactamente lo que `config_sha` intenta
    evitar (decisions/0017).
    """
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    if not strict:
        return
    faltantes = check_schema(conn)
    if faltantes:
        detalle = "; ".join(f"{t}: faltan {sorted(c)}" for t, c in faltantes.items())
        raise SchemaDrift(
            f"La base existe con un esquema anterior al de schema.sql ({detalle}). "
            "Si no tiene datos que conservar, bórrala y vuelve a crearla; si los "
            "tiene, migra con ALTER TABLE y registra la migración como decisión."
        )


def init_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    apply_schema(conn)
    return conn


def table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    return [r["name"] for r in rows]


def distinct_config_shas(conn: sqlite3.Connection, table: str = "backtest_results") -> list[str]:
    """Hashes de configuración presentes en una tabla.

    Más de uno significa que el experimento **no** es homogéneo: hubo un cambio
    de umbrales a mitad de camino y los resultados anteriores y posteriores no
    son comparables. Es exactamente la comprobación que el repo preview no
    podía hacer sobre sus propios datos (decisions/0017).
    """
    if table not in TABLES:
        raise ValueError(f"Tabla desconocida: {table!r}. Usar {TABLES}.")
    rows = conn.execute(f"SELECT DISTINCT config_sha FROM {table}").fetchall()
    return sorted(r["config_sha"] for r in rows)
