import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_periodo": (20, 60, "int"),
    "compresion_pct": (0.05, 0.30, "float"),
    "vol_mult": (1.0, 1.8, "float"),
    "atr_mult": (1.0, 3.5, "float"),
    "max_barras": (30, 100, "int"),
}


def indicators(df, canal_periodo, compresion_pct, vol_mult, atr_mult, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Ancho de canal sobre las p barras previas (excluye la barra actual)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    roll_max_prev = prev_high.rolling(canal_periodo, min_periods=canal_periodo).max()
    roll_min_prev = prev_low.rolling(canal_periodo, min_periods=canal_periodo).min()

    # Ancho de canal incluyendo la barra actual (para medir compresion en tiempo real)
    roll_max_incl = high.rolling(canal_periodo, min_periods=canal_periodo).max()
    roll_min_incl = low.rolling(canal_periodo, min_periods=canal_periodo).min()
    width = (roll_max_incl - roll_min_incl) / close

    # Percentil del ancho actual dentro de sus ultimos 250 valores (solo pasado+actual)
    lookback = 250
    width_rank = width.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    vol_mean = volume.rolling(canal_periodo, min_periods=canal_periodo).mean()
    vol_ratio = volume / vol_mean

    # ATR clasico (Wilder simplificado con media movil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(canal_periodo, min_periods=canal_periodo).mean()

    channel_mean_prev = ((roll_max_prev + roll_min_prev) / 2.0)

    out = pd.DataFrame(index=df.index)
    out["width"] = width
    out["width_rank"] = width_rank
    out["roll_max_prev"] = roll_max_prev
    out["channel_mean_prev"] = channel_mean_prev
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, canal_periodo, compresion_pct, vol_mult, atr_mult, max_barras):
    ind = indicators(df, canal_periodo, compresion_pct, vol_mult, atr_mult, max_barras)
    close = df["close"]

    compresion_prev = ind["width_rank"].shift(1) <= compresion_pct
    breakout = close > ind["roll_max_prev"]
    vol_ok = ind["vol_ratio"] > vol_mult

    entries = (compresion_prev & breakout & vol_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    trail_high = -np.inf

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    channel_mean_vals = ind["channel_mean_prev"].to_numpy()
    entries_vals = entries.to_numpy()

    for i in range(n):
        if in_position:
            trail_high = max(trail_high, close_vals[i])
            atr_i = atr_vals[i]
            stop_hit = (
                not math.isnan(atr_i)
                and close_vals[i] < (trail_high - atr_mult * atr_i)
            )
            mean_i = channel_mean_vals[i]
            below_mean = (not math.isnan(mean_i)) and (close_vals[i] < mean_i)
            time_hit = (i - entry_idx) >= max_barras

            if stop_hit or below_mean or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                trail_high = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                trail_high = close_vals[i]

    return entries, exits