"""Consultas agregadas sobre todo el experimento, no sobre una estrategia.

`carga.py` responde "cómo le fue a ESTA estrategia". Este módulo responde las
preguntas del nivel de arriba: dónde mueren las ideas, qué propone cada equipo,
cuántas sobreviven y cuáles son las mejores.

POR QUÉ VIVE AQUÍ Y NO EN EL CUADERNO
    Un cuaderno con SQL incrustado es imposible de testear y se copia mal entre
    análisis. Aquí las consultas se prueban, y el cuaderno queda con lo que un
    cuaderno debe tener: qué mirar y cómo dibujarlo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from team_agent.persistence.db import connect

# Orden del embudo: por dónde pasa una idea y en qué punto puede morir.
ETAPAS = ("coder", "optimizer", "gates")

# Familias de motivos de rechazo. Agrupar importa porque el texto del veto
# incluye cifras concretas ("DSR 0.41 tras 25 ensayos"), así que contar cadenas
# literales daría un motivo distinto por estrategia y ningún patrón.
FAMILIAS_DE_RECHAZO = (
    ("borde del rango", "óptimo cae en el borde"),
    ("entorno frágil", "entorno frágil"),
    ("sin operaciones", "ningún ensayo produjo"),
    ("evidencia insuficiente", "evidencia insuficiente"),
    # ANTES que la de evaluación: el texto del gate del ajuste (decisions/0143)
    # contiene el de gate 2 entero, y gana la primera familia que coincide.
    ("costes en el ajuste", "doble de costes en el tramo de ajuste"),
    ("no sobrevive a los costes", "no sobrevive al doble de costes"),
    ("sesgo de selección (DSR)", "sesgo de selección"),
    ("rechazo del Challenger", "Challenger la rechaza"),
    ("usa datos futuros", "datos futuros"),
    ("parámetro muerto", "no cambian ninguna señal"),
    ("respuesta cortada", "se cortó"),
    ("código inválido", "falta la función"),
    ("señal que no dispara", "no dispara nunca"),
)


def _conn(experiment_dir: str | Path):
    return connect(Path(experiment_dir) / "experiment.db")


def sesiones(experiment_dir: str | Path = "experiment") -> pd.DataFrame:
    """Una fila por sesión, con su embudo y su coste.

    `n_approved` se deja tal cual porque es un dato histórico —lo que la sesión
    reportó cuando corrió— y se AGREGA `aprobadas_vigentes`, contado sobre
    `strategies`, que es la única fuente de verdad sobre qué está aprobado hoy.
    Las dos difieren en diez sesiones: el re-juicio completo (decisions/0067)
    cambió estados sin tocar el contador de la sesión que las produjo, y quien
    sume la columna obtiene menos de la mitad de las aprobadas reales
    (decisions/0075).
    """
    with _conn(experiment_dir) as c:
        df = pd.read_sql_query(
            "SELECT * FROM sessions ORDER BY team, session_num", c)
        vigentes = pd.read_sql_query(
            "SELECT team, session_num, COUNT(*) AS aprobadas_vigentes"
            " FROM strategies WHERE status = 'ACTIVE'"
            " GROUP BY team, session_num", c)
    if df.empty:
        df["aprobadas_vigentes"] = pd.Series(dtype="int64")
        return df
    df = df.merge(vigentes, on=["team", "session_num"], how="left")
    df["aprobadas_vigentes"] = df["aprobadas_vigentes"].fillna(0).astype("int64")
    return df


def estrategias(experiment_dir: str | Path = "experiment") -> pd.DataFrame:
    """Todas las estrategias con sus métricas de los dos tramos.

    Incluye las que murieron antes del backtest: sus columnas de métricas
    quedan vacías, y esa ausencia es información —dice hasta dónde llegó.
    """
    sql = """
        SELECT s.id, s.team, s.session_num, s.name, s.symbol, s.timeframe,
               s.status, s.n_trades_is, s.n_trades_oos, s.veto_reason,
               s.created_at, s.code_file, s.best_params,
               v.deflated_sharpe, v.plateau_width, v.monkey_p_value,
               v.sharpe_at_2x_costs, v.challenger_verdict,
               v.tiempo_en_mercado, v.sharpe_referencia,
               bi.sharpe AS sharpe_is, bi.total_return AS retorno_is,
               bi.max_dd AS dd_is,
               bo.sharpe AS sharpe_oos, bo.total_return AS retorno_oos,
               bo.max_dd AS dd_oos, bo.profit_factor AS pf_oos,
               bo.win_rate AS aciertos_oos
        FROM strategies s
        LEFT JOIN validation_reports v ON v.strategy_id = s.id
        LEFT JOIN backtest_results bi ON bi.strategy_id = s.id AND bi.phase='insample'
        LEFT JOIN backtest_results bo ON bo.strategy_id = s.id AND bo.phase='outsample'
        ORDER BY s.created_at
    """
    with _conn(experiment_dir) as c:
        df = pd.read_sql_query(sql, c)
    df["aprobada"] = df["status"] == "ACTIVE"
    df["etapa"] = df.apply(_etapa_de_caida, axis=1)
    df["familia_rechazo"] = df["veto_reason"].map(familia_de)
    if "sharpe_oos" in df and "sharpe_referencia" in df:
        df["exceso_sobre_referencia"] = df["sharpe_oos"] - df["sharpe_referencia"]
    return df


def _etapa_de_caida(fila) -> str:
    """Hasta dónde llegó la idea. Se deduce de qué evidencia dejó.

    Cuidado con los nulos: SQLite devuelve NULL, pandas lo convierte en `NaN`,
    y **`if nan:` es verdadero**. Comprobar `if fila["best_params"]:` daba por
    optimizada toda estrategia que ni siquiera había compilado, y el embudo
    decía que las 37 superaban el Coder cuando diez habían muerto ahí.
    """
    if fila["status"] == "ACTIVE":
        return "aprobada"
    if pd.notna(fila["deflated_sharpe"]) or (fila["n_trades_oos"] or 0) > 0:
        return "gates"
    if isinstance(fila["best_params"], str) and fila["best_params"].strip() not in ("", "{}"):
        return "optimizer"
    motivo = fila["veto_reason"] if isinstance(fila["veto_reason"], str) else ""
    if "borde" in motivo or "entorno frágil" in motivo or "ensayo" in motivo:
        return "optimizer"
    return "coder"


def familia_de(motivo) -> str:
    """Agrupa el texto del veto en una familia comparable entre equipos.

    Acepta lo que venga: una estrategia aprobada no tiene motivo, y pandas
    entrega ese hueco como NaN y no como None.
    """
    if not isinstance(motivo, str) or not motivo.strip():
        return "sin motivo"
    for nombre, marca in FAMILIAS_DE_RECHAZO:
        if marca.lower() in motivo.lower():
            return nombre
    return "otros"


def embudo(df: pd.DataFrame) -> pd.Series:
    """Cuántas ideas quedan vivas al entrar en cada etapa.

    Es acumulativo hacia abajo: una idea que llega a los gates pasó por el
    Coder y el Optimizer, así que cuenta en los tres.
    """
    total = len(df)
    caen = df["etapa"].value_counts()
    return pd.Series({
        "Ideas con código pedido": total,
        "Superan el Coder": total - caen.get("coder", 0),
        "Superan el Optimizer": total - caen.get("coder", 0) - caen.get("optimizer", 0),
        "Aprobadas": int(df["aprobada"].sum()),
    })


def mejores(df: pd.DataFrame, n: int = 50, solo_aprobadas: bool = True) -> pd.DataFrame:
    """Las mejores por Sharpe fuera de muestra.

    Ordena por el tramo que la estrategia no vio hasta el final. Ordenar por el
    de dentro de muestra premiaría el sobreajuste, que es justo lo contrario de
    lo que interesa mirar.
    """
    d = df[df["aprobada"]] if solo_aprobadas else df[df["sharpe_oos"].notna()]
    return d.sort_values("sharpe_oos", ascending=False).head(n)


def reparto(df: pd.DataFrame, columna: str) -> pd.Series:
    return df[columna].value_counts()


def modelos_por_sesion(ses: pd.DataFrame) -> pd.DataFrame:
    """Qué modelo ocupó cada rol en cada sesión.

    Con un equipo definido como familia y no como modelo único
    (decisions/0034), leer un resultado exige saberlo.
    """
    filas = []
    for _, s in ses.iterrows():
        modelos = json.loads(s["models"] or "{}")
        filas.append({"team": s["team"], "session_num": s["session_num"], **modelos})
    return pd.DataFrame(filas)
