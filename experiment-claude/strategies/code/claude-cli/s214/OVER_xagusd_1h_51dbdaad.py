import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "hora_salida": (0, 9, "int"),
    "vol_max": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_filtro": (20, 100, "int"),
}


def indicators(df, hora_cierre, hora_salida, vol_max, atr_n, ma_filtro):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # Rango verdadero (True Range) de la barra actual, usando solo el cierre
    # de la barra anterior (sin datos futuros).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    sma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "hour": hour,
            "true_range": tr,
            "atr": atr,
            "sma_close": sma,
            "umbral_vol": vol_max * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_salida, vol_max, atr_n, ma_filtro):
    ind = indicators(df, hora_cierre, hora_salida, vol_max, atr_n, ma_filtro)
    close = df["close"]

    es_hora_cierre = ind["hour"] == hora_cierre
    es_hora_salida = ind["hour"] == hora_salida

    filtro_vol = ind["true_range"] < ind["umbral_vol"]
    filtro_tendencia = close > ind["sma_close"]

    entries = (es_hora_cierre & filtro_vol & filtro_tendencia).fillna(False)
    exits = es_hora_salida.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits