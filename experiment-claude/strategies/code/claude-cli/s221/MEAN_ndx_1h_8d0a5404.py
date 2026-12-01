import pandas as pd
import numpy as np
import math


PARAM_SPACE = {
    "k": (2, 6, "int"),
    "atr_mult": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _down_streak(close):
    # numero de cierres consecutivos descendentes que terminan en la barra actual
    is_down = (close < close.shift(1)).astype(int)
    reset = is_down.eq(0)
    grp = reset.cumsum()
    streak = is_down.groupby(grp).cumsum()
    streak = streak.where(~reset, 0)
    return streak


def indicators(df, k, atr_mult, atr_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    down_streak = _down_streak(close)

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    # ATR medido en la barra previa al inicio de la secuencia de k barras
    atr_at_start = atr.shift(k)

    # retorno acumulado (en precio) de las k barras que forman la secuencia
    cum_move = close - close.shift(k)
    threshold = -atr_mult * atr_at_start

    # volumen de tics de la ultima barra vs. media de las k-1 previas
    vol_prev_mean = volume.shift(1).rolling(k - 1, min_periods=k - 1).mean()
    vol_ratio = volume / vol_prev_mean

    cond_a = down_streak >= k
    cond_b = cum_move < threshold
    cond_c = volume < vol_prev_mean

    raw_signal = (cond_a & cond_b & cond_c).fillna(False)

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "atr": atr,
            "atr_at_start": atr_at_start,
            "cum_move": cum_move,
            "threshold": threshold,
            "volume": volume,
            "vol_prev_mean": vol_prev_mean,
            "vol_ratio": vol_ratio,
            "raw_signal": raw_signal.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_mult, atr_n, hold_max):
    ind = indicators(df, k, atr_mult, atr_n, hold_max)
    raw_signal = ind["raw_signal"].fillna(0).astype(bool).to_numpy()

    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_high or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0
        else:
            if raw_signal[i]:
                entries_arr[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits