import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (10, 60, "int"),      # N: barras para el canal de Donchian de entrada
    "exit_lookback": (5, 30, "int"),        # M: barras para el canal de Donchian de salida (M < N)
    "atr_short_period": (3, 15, "int"),     # ventana corta del rango verdadero (expansión reciente)
    "atr_long_period": (15, 60, "int"),     # ventana larga del rango verdadero (referencia de calma)
    "expansion_k": (0.8, 1.8, "float"),     # umbral K: exige atr_corto > K * atr_largo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_lookback, exit_lookback, atr_short_period, atr_long_period, expansion_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canales de Donchian construidos solo con barras PREVIAS (shift(1) evita
    # incluir la barra actual, que es la que estamos evaluando para entrar/salir).
    donchian_upper_entry = high.rolling(entry_lookback).max().shift(1)
    donchian_lower_exit = low.rolling(exit_lookback).min().shift(1)

    true_range = _true_range(df)
    atr_short = true_range.rolling(atr_short_period).mean()
    atr_long = true_range.rolling(atr_long_period).mean()

    expansion_ratio = atr_short / atr_long
    expansion_threshold = pd.Series(expansion_k, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_upper_entry"] = donchian_upper_entry
    out["donchian_lower_exit"] = donchian_lower_exit
    out["true_range"] = true_range
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["expansion_ratio"] = expansion_ratio
    out["expansion_threshold"] = expansion_threshold
    return out


def generate_signals(df, entry_lookback, exit_lookback, atr_short_period, atr_long_period, expansion_k):
    ind = indicators(
        df,
        entry_lookback=entry_lookback,
        exit_lookback=exit_lookback,
        atr_short_period=atr_short_period,
        atr_long_period=atr_long_period,
        expansion_k=expansion_k,
    )

    breakout = ind["close"] > ind["donchian_upper_entry"]
    range_expansion = ind["expansion_ratio"] > ind["expansion_threshold"]
    entries = (breakout & range_expansion).fillna(False)

    exits = (ind["close"] < ind["donchian_lower_exit"]).fillna(False)

    return entries, exits