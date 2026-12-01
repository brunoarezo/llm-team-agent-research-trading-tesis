import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_atr": (5, 15, "int"),      # ventana corta de rango medio verdadero
    "long_atr": (30, 80, "int"),      # ventana larga de rango medio verdadero
    "comp_ratio": (0.3, 0.9, "float"),  # umbral de contraccion extrema (short/long)
    "trend_n": (20, 100, "int"),      # media movil de sesgo alcista de fondo
    "hold_max": (10, 60, "int"),      # barras maximas en posicion
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    tr = pd.concat([a, b, c], axis=1).max(axis=1)
    return tr


def indicators(df, short_atr, long_atr, comp_ratio, trend_n, hold_max):
    tr = _true_range(df)

    atr_short = tr.rolling(short_atr).mean()
    atr_long = tr.rolling(long_atr).mean()
    ratio = atr_short / atr_long

    trend_ma = df["close"].rolling(trend_n).mean()

    # nivel de stop: minimo de las 'short_atr' barras previas a la barra actual
    # (no incluye la barra actual, por eso el shift(1))
    pre_bar_low = df["low"].rolling(short_atr).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["comp_ratio_val"] = ratio
    out["trend_ma"] = trend_ma
    out["pre_bar_low"] = pre_bar_low

    return out


def generate_signals(df, short_atr, long_atr, comp_ratio, trend_n, hold_max):
    ind = indicators(df, short_atr, long_atr, comp_ratio, trend_n, hold_max)

    close = df["close"]

    # --- entrada: contraccion extrema de rango + sesgo alcista de fondo ---
    compression = ind["atr_short"] < (comp_ratio * ind["atr_long"])
    uptrend_bias = close > ind["trend_ma"]

    entries = (compression & uptrend_bias).fillna(False)

    # --- salida por expansion consumada ---
    expansion_exit = (ind["atr_short"] > ind["atr_long"]).fillna(False)

    # --- salida por tiempo maximo de hold, contado desde la ultima entrada ---
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()
    has_had_entry = entry_id > 0
    hold_exit = (has_had_entry & (bars_since_entry >= hold_max)).fillna(False)

    # --- salida por stop en el minimo previo a la entrada ---
    stop_level_raw = ind["pre_bar_low"].where(entries)
    stop_level = stop_level_raw.ffill()
    stop_exit = (close < stop_level).fillna(False)

    exits = (expansion_exit | hold_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits