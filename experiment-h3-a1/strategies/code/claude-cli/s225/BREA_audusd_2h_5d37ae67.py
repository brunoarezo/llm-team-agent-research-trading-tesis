import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "pct_contraccion": (10.0, 60.0, "float"),
    "exit_ma": (5, 40, "int"),
    "stop_mult": (0.5, 5.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, lookback, pct_contraccion, exit_ma, stop_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de N barras ya cerradas: max/min de high/low entre t-lookback y t-1.
    channel_high = high.shift(1).rolling(lookback).max()
    channel_low = low.shift(1).rolling(lookback).min()
    prev_close = close.shift(1)

    # Rango relativo del canal cerrado (medida de contracción).
    R = (channel_high - channel_low) / prev_close

    # Umbral de contracción: percentil pct_contraccion de R sobre las
    # últimas 250 barras (rolling, sin mirar al futuro: cada R ya solo usa
    # datos cerrados hasta t-1, y el cuantil rolling en t solo agrega R
    # hasta t).
    R_threshold = R.rolling(250, min_periods=50).quantile(pct_contraccion / 100.0)

    # Media móvil de salida sobre el cierre.
    exit_ma_series = close.rolling(exit_ma).mean()

    # ATR de 14 barras (True Range clásico).
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    out["R"] = R
    out["R_threshold"] = R_threshold
    out["exit_ma"] = exit_ma_series
    out["atr14"] = atr14
    return out


def generate_signals(df, lookback, pct_contraccion, exit_ma, stop_mult, hold_max):
    ind = indicators(df, lookback, pct_contraccion, exit_ma, stop_mult, hold_max)

    close = df["close"]
    channel_high = ind["channel_high"]
    R = ind["R"]
    R_threshold = ind["R_threshold"]
    exit_ma_series = ind["exit_ma"]
    atr14 = ind["atr14"]
    atr_prev = atr14.shift(1)  # ATR medido en la barra previa a la entrada

    breakout_raw = (close > channel_high) & (R < R_threshold)
    breakout_raw = breakout_raw.fillna(False).to_numpy()

    close_v = close.to_numpy()
    exit_ma_v = exit_ma_series.to_numpy()
    atr_prev_v = atr_prev.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_v[i]

            stop_hit = False
            if not np.isnan(entry_atr):
                if (c - entry_price) < -stop_mult * entry_atr:
                    stop_hit = True

            ma_exit = False
            em = exit_ma_v[i]
            if not np.isnan(em) and c < em:
                ma_exit = True

            time_exit = bars_held >= hold_max

            if stop_hit or ma_exit or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if breakout_raw[i]:
                ap = atr_prev_v[i]
                if not np.isnan(ap):
                    entries[i] = True
                    in_position = True
                    entry_price = close_v[i]
                    entry_atr = ap
                    bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits