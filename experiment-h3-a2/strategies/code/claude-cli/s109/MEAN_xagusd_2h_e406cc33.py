import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # ventana corta para el ATR de rango realizado
    "ratio_umbral": (0.3, 0.9, "float"),  # umbral de compresion: atr_corto/atr_largo
    "ma_n": (10, 60, "int"),          # ventana de la media movil de tendencia
    "hold_bars": (3, 20, "int"),      # barras en posicion antes de salir por tiempo
    "exit_mult": (1.5, 4.0, "float"), # multiplo del ATR largo para salida anticipada
}


def indicators(df, atr_n, ratio_umbral, ma_n, hold_bars, exit_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    # ATR corto y largo calculados con informacion hasta t-1 (shift antes del rolling)
    atr_short = rng.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    atr_long = rng.shift(1).rolling(window=10 * atr_n, min_periods=10 * atr_n).mean()
    ratio = atr_short / atr_long

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    denom = (high - low).replace(0.0, np.nan)
    range_pos = (close - low) / denom
    range_pos = range_pos.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["ratio"] = ratio
    out["ma"] = ma
    out["range_pos"] = range_pos
    return out


def generate_signals(df, atr_n, ratio_umbral, ma_n, hold_bars, exit_mult):
    ind = indicators(df, atr_n, ratio_umbral, ma_n, hold_bars, exit_mult)

    close = df["close"]
    open_ = df["open"]

    cond_compression = ind["ratio"] < ratio_umbral
    cond_trend = close > ind["ma"]
    cond_range_pos = ind["range_pos"] > 0.5

    entries = cond_compression & cond_trend & cond_range_pos
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars despues de cada entrada
    time_exit = entries.shift(hold_bars, fill_value=False).astype(bool)

    # Salida anticipada: rango explosivo y cierre bajista dentro de la misma barra
    early_exit_cond = (ind["range"] > exit_mult * ind["atr_long"]) & (close < open_)
    early_exit_cond = early_exit_cond.fillna(False).astype(bool)

    exits = time_exit | early_exit_cond
    exits = exits.fillna(False).astype(bool)

    return entries, exits