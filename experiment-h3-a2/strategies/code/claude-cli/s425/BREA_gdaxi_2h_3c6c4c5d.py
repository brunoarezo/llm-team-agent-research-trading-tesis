import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 110, "int"),
    "margen_atr": (0.05, 0.6, "float"),
    "atr_n": (10, 40, "int"),
    "salida_n": (5, 30, "int"),
    "filtro_atr_mult": (1.1, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, margen_atr, atr_n, salida_n, filtro_atr_mult):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_slow = tr.rolling(atr_n * 4, min_periods=atr_n * 4).mean()

    donchian_high_prev = close.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    exit_low_prev = close.shift(1).rolling(salida_n, min_periods=salida_n).min()

    umbral_entrada = donchian_high_prev + margen_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_slow"] = atr_slow
    out["donchian_high_prev"] = donchian_high_prev
    out["exit_low_prev"] = exit_low_prev
    out["umbral_entrada"] = umbral_entrada
    out["atr_ratio"] = atr / atr_slow
    return out


def generate_signals(df, donchian_n, margen_atr, atr_n, salida_n, filtro_atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_n, margen_atr, atr_n, salida_n, filtro_atr_mult)

    filtro_ok = ind["atr_ratio"] < filtro_atr_mult

    entries = (close > ind["umbral_entrada"]) & filtro_ok
    exits = close < ind["exit_low_prev"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits