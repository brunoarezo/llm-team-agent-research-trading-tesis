import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (20, 120, "int"),
    "atr_corto": (5, 20, "int"),
    "atr_largo": (30, 80, "int"),
    "ratio_contraccion": (0.5, 0.95, "float"),
    "hold_max": (10, 80, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, tendencia_n, atr_corto, atr_largo, ratio_contraccion, hold_max):
    close = df["close"]

    ma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    tr = _true_range(df)
    atr_short = tr.rolling(window=atr_corto, min_periods=atr_corto).mean()
    atr_long = tr.rolling(window=atr_largo, min_periods=atr_largo).mean()

    ratio_rango = atr_short / atr_long

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma_tendencia
    out["atr_corto"] = atr_short
    out["atr_largo"] = atr_long
    out["ratio_rango"] = ratio_rango
    out["umbral_contraccion"] = ratio_contraccion
    return out


def generate_signals(df, tendencia_n, atr_corto, atr_largo, ratio_contraccion, hold_max):
    ind = indicators(df, tendencia_n, atr_corto, atr_largo, ratio_contraccion, hold_max)

    close = df["close"]

    # Todo evaluado sobre la barra ya cerrada anterior a la actual: se usa shift(1)
    # para que la decisión de la barra t dependa solo de información disponible
    # al cierre de t-1, evitando lookahead.
    close_prev = close.shift(1)
    ma_prev = ind["ma_tendencia"].shift(1)
    ratio_prev = ind["ratio_rango"].shift(1)

    tendencia_alcista = close_prev > ma_prev
    rango_contraido = ratio_prev < ratio_contraccion

    entries = (tendencia_alcista & rango_contraido).fillna(False)

    salida_tendencia = (close_prev < ma_prev).fillna(False)

    # Conteo de barras desde la última entrada, para la salida por tiempo máximo.
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_idx - entry_idx
    salida_tiempo = (bars_since_entry >= hold_max).fillna(False)

    exits = (salida_tendencia | salida_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits