import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_vol": (0.002, 0.02, "float"),
    "n_filtro": (5, 30, "int"),
    "hora_cierre": (12, 16, "int"),
    "hora_apertura": (7, 11, "int"),
}


def indicators(df, atr_n, umbral_vol, n_filtro, hora_cierre, hora_apertura):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    vol_ratio = atr / close

    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    # Bar que cierra la sesión de Tokio: última barra de 2h con hora <= hora_cierre
    # antes de que el siguiente hueco horario de 2h supere el umbral.
    es_cierre_sesion = (hour <= hora_cierre) & ((hour + 2) > hora_cierre)

    # Bar que reabre la sesión: primera barra de 2h con hora >= hora_apertura.
    es_apertura_sesion = (hour >= hora_apertura) & ((hour - 2) < hora_apertura)

    out = pd.DataFrame(
        {
            "atr": atr,
            "vol_ratio": vol_ratio,
            "sma_filtro": sma_filtro,
            "hour": hour,
            "es_cierre_sesion": es_cierre_sesion,
            "es_apertura_sesion": es_apertura_sesion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, umbral_vol, n_filtro, hora_cierre, hora_apertura):
    ind = indicators(df, atr_n, umbral_vol, n_filtro, hora_cierre, hora_apertura)
    close = df["close"]

    filtro_vol = ind["vol_ratio"] < umbral_vol
    filtro_tendencia = close > ind["sma_filtro"]

    entries = ind["es_cierre_sesion"] & filtro_vol & filtro_tendencia
    exits = ind["es_apertura_sesion"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits