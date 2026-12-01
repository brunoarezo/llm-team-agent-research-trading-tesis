"""Añade las columnas del debate arbitrado a una base ya existente (decisions/0095).

Las sesiones anteriores a la migración corrieron todas en una sola pasada, así
que se rellenan con `'una_pasada'`. Es un hecho, no una suposición: el modo no
existía y no había segunda ronda que correr.

`challenger_verdict_r1` se rellena con `challenger_verdict`, por el mismo
motivo: sin segunda ronda, el veredicto de la ronda 1 ES el final.

    python -m team_agent.scripts.migrar_debate experiment experiment-claude
"""
import sys
from pathlib import Path

from team_agent.persistence.db import check_schema, connect

COLUMNAS = {
    "validation_reports": [
        ("debate_mode", "TEXT"), ("challenger_verdict_r1", "TEXT"),
        ("objecion_eje", "TEXT"), ("objecion_sonda", "TEXT"),
        ("objecion_parametro", "INTEGER"), ("objecion_umbral", "REAL"),
        ("objecion_direccion", "TEXT"), ("objecion_enunciado", "TEXT"),
        ("sonda_valor", "REAL"), ("sonda_detalle", "TEXT"),
        ("objecion_refutada", "INTEGER"),
        # Se queda en NULL para las filas viejas y eso es lo correcto: no hubo
        # ronda 2 que dictaminara. Rellenarla con 0 diría que se intentó y
        # falló, que es falso.
        ("ronda2_dictamino", "INTEGER"),
    ],
    "sessions": [("debate_mode", "TEXT")],
}

for base in sys.argv[1:] or ["experiment", "experiment-claude"]:
    ruta = Path(base) / "experiment.db"
    if not ruta.exists():
        print(f"  {base}: no existe, se salta")
        continue
    with connect(ruta) as c:
        for tabla, columnas in COLUMNAS.items():
            tiene = {r["name"] for r in c.execute(f"PRAGMA table_info({tabla})")}
            for nombre, tipo in columnas:
                if nombre not in tiene:
                    c.execute(f"ALTER TABLE {tabla} ADD COLUMN {nombre} {tipo}")
        n = c.execute(
            "UPDATE validation_reports SET debate_mode = 'una_pasada',"
            " challenger_verdict_r1 = challenger_verdict"
            " WHERE debate_mode IS NULL").rowcount
        s = c.execute(
            "UPDATE sessions SET debate_mode = 'una_pasada'"
            " WHERE debate_mode IS NULL").rowcount
        c.commit()
        print(f"  {base}: {n} informes y {s} sesiones marcados 'una_pasada'")
        falta = check_schema(c)
        print(f"    deriva de esquema restante: {falta or 'ninguna'}")
