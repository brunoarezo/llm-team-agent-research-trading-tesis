import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),
    "min_activity_ratio": (0.8, 2.5, "float"),
    "act_lookback": (10, 80, "int"),
    "trail_atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, donchian_n, min_activity_ratio, act_lookback, trail_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian (máximo previo, excluyendo la barra actual)
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Actividad (volumen de tics) relativa a su propia media reciente,
    # excluyendo la barra actual para no mezclar pasado con futuro.
    activity_mean = volume.rolling(act_lookback).mean().shift(1)
    activity_ratio = volume / activity_mean

    # ATR(14) para el trailing de candelabro
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame({
        "donchian_high": donchian_high,
        "activity_mean": activity_mean,
        "activity_ratio": activity_ratio,
        "atr": atr,
    }, index=df.index)
    return out


def generate_signals(df, donchian_n, min_activity_ratio, act_lookback, trail_atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_n, min_activity_ratio, act_lookback, trail_atr_mult)

    donchian_high = ind["donchian_high"]
    activity_ratio = ind["activity_ratio"]
    atr = ind["atr"]

    breakout = close > donchian_high
    activity_ok = activity_ratio >= min_activity_ratio
    entries_raw = (breakout & activity_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = -np.inf

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                peak_close = close.iloc[i]
        else:
            if close.iloc[i] > peak_close:
                peak_close = close.iloc[i]
            cur_atr = atr.iloc[i]
            if pd.isna(cur_atr):
                continue
            trail_stop = peak_close - trail_atr_mult * cur_atr
            if close.iloc[i] < trail_stop:
                exits.iloc[i] = True
                in_position = False
                peak_close = -np.inf

    return entries, exits