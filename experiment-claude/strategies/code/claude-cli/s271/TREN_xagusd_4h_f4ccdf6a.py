import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 200, "int"),
    "ma_corta": (10, 50, "int"),
    "n_breakout": (10, 60, "int"),
    "m_stop": (5, 40, "int"),
    "vol_mult": (0.8, 2.0, "float"),
}


def indicators(df, ma_larga, ma_corta, n_breakout, m_stop, vol_mult):
    close = df["close"]
    volume = df["volume"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()

    max_prev_n = close.shift(1).rolling(n_breakout).max()
    min_prev_m = df["low"].shift(1).rolling(m_stop).min()

    vol_media_larga = volume.rolling(ma_larga).mean()
    vol_umbral = vol_media_larga * vol_mult

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["max_prev_n"] = max_prev_n
    out["min_prev_m"] = min_prev_m
    out["volume"] = volume
    out["vol_media_larga"] = vol_media_larga
    out["vol_umbral"] = vol_umbral
    return out


def generate_signals(df, ma_larga, ma_corta, n_breakout, m_stop, vol_mult):
    close = df["close"]

    ind = indicators(df, ma_larga, ma_corta, n_breakout, m_stop, vol_mult)

    condicion_tendencia = close > ind["sma_larga"]
    condicion_breakout = close > ind["max_prev_n"]
    condicion_participacion = ind["volume"] > ind["vol_umbral"]

    entries = condicion_tendencia & condicion_breakout & condicion_participacion
    entries = entries.fillna(False)

    salida_ma_corta = close < ind["sma_corta"]

    # Stop: mínimo de m barras previas a la entrada, propagado mientras dure
    # la posición conceptual usando el nivel calculado al momento de cada
    # posible entrada (sin usar información futura).
    nivel_stop = ind["min_prev_m"].where(entries).ffill()
    salida_stop = close < nivel_stop

    exits = (salida_ma_corta | salida_stop).fillna(False)

    return entries, exits