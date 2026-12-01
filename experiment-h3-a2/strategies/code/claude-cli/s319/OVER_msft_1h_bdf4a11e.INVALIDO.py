import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),
    "pos_cierre": (0.3, 0.9, "float"),
}


def _session_position(df):
    """Posicion del cierre dentro del rango del dia, usando solo barras
    ya cerradas del mismo dia (sin look-ahead)."""
    dia = df.index.normalize()
    high_dia = df["high"].groupby(dia).cummax()
    low_dia = df["low"].groupby(dia).cummin()
    rango = high_dia - low_dia
    pos = (df["close"] - low_dia) / rango.replace(0, np.nan)
    return pos, high_dia, low_dia


def indicators(df, n_tendencia, pos_cierre):
    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()
    pos, high_dia, low_dia = _session_position(df)

    dia = df.index.normalize()
    es_ultima_barra_dia = dia != dia.to_series().shift(-1).values

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["high_dia_acumulado"] = high_dia
    out["low_dia_acumulado"] = low_dia
    out["pos_cierre_sesion"] = pos
    out["es_ultima_barra_dia"] = es_ultima_barra_dia
    out["es_primera_barra_dia"] = dia != dia.to_series().shift(1).values
    return out


def generate_signals(df, n_tendencia, pos_cierre):
    ind = indicators(df, n_tendencia, pos_cierre)

    cond_tendencia = df["close"] > ind["sma_tendencia"]
    cond_pos = ind["pos_cierre_sesion"] > pos_cierre

    entries = cond_tendencia & cond_pos & ind["es_ultima_barra_dia"]
    entries = entries.fillna(False)

    exits = ind["es_primera_barra_dia"].fillna(False)
    # No se puede salir en la misma barra de entrada
    exits = exits & (~entries)

    return entries, exits