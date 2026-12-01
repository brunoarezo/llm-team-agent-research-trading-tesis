import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "pos_cierre": (0.1, 0.5, "float"),
    "atr_n": (5, 30, "int"),
    "vol_min": (0.7, 1.5, "float"),
    "salida_n": (5, 30, "int"),
}


def indicators(df, don_n, pos_cierre, atr_n, vol_min, salida_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de las don_n barras ANTERIORES (excluida la actual)
    donchian_high = high.rolling(don_n).max().shift(1)

    # Canal de Donchian de salida (opuesto): mínimo de las salida_n barras ANTERIORES
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    # Posición del cierre dentro del rango de la propia barra
    rango = (high - low).replace(0, np.nan)
    umbral_close = high - pos_cierre * rango

    # ATR (True Range suavizado con media simple de atr_n barras)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_media_100 = atr.rolling(100).mean()
    atr_umbral = atr_media_100 * vol_min

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["umbral_close"] = umbral_close
    out["atr"] = atr
    out["atr_media_100"] = atr_media_100
    out["atr_umbral"] = atr_umbral
    return out


def generate_signals(df, don_n, pos_cierre, atr_n, vol_min, salida_n):
    ind = indicators(df, don_n, pos_cierre, atr_n, vol_min, salida_n)
    close = df["close"]

    ruptura = close > ind["donchian_high"]
    cierre_fuerte = close > ind["umbral_close"]
    volatilidad_ok = ind["atr"] > ind["atr_umbral"]

    entries = (ruptura & cierre_fuerte & volatilidad_ok).fillna(False)

    exits = (close < ind["donchian_low_exit"]).fillna(False)

    return entries, exits