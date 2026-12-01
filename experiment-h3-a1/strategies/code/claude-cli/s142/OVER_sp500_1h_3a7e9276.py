import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "hora_apertura": (8, 16, "int"),
    "pos_max": (0.3, 0.7, "float"),
    "tendencia_n": (20, 150, "int"),
}


def indicators(df, hora_cierre, hora_apertura, pos_max, tendencia_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    dias = df.index.normalize()

    session_high = high.groupby(dias).cummax()
    session_low = low.groupby(dias).cummin()
    rango_sesion = session_high - session_low

    pos = (close - session_low) / rango_sesion.replace(0, np.nan)

    trend_ma = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    out = pd.DataFrame(
        {
            "session_high": session_high,
            "session_low": session_low,
            "rango_sesion": rango_sesion,
            "pos": pos,
            "trend_ma": trend_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, pos_max, tendencia_n):
    ind = indicators(df, hora_cierre, hora_apertura, pos_max, tendencia_n)
    close = df["close"]
    horas = df.index.hour

    es_barra_cierre = pd.Series(horas == hora_cierre, index=df.index)
    es_barra_apertura = pd.Series(horas == hora_apertura, index=df.index)

    filtro_retroceso = ind["pos"] < pos_max
    filtro_tendencia = close > ind["trend_ma"]

    entries = es_barra_cierre & filtro_retroceso.fillna(False) & filtro_tendencia.fillna(False)
    exits = es_barra_apertura

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits