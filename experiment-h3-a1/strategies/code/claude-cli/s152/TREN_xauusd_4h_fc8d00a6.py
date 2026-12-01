import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 100, "int"),
    "ma_n": (30, 150, "int"),
    "exit_n": (10, 60, "int"),
    "atr_mult": (2.0, 6.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, don_n, ma_n, exit_n, atr_mult, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(don_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    ma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["atr"] = atr
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, don_n, ma_n, exit_n, atr_mult, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, don_n, ma_n, exit_n, atr_mult, atr_n)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    ma = ind["ma"]
    atr = ind["atr"]

    breakout = close > donchian_high
    above_ma = close > ma
    entries = (breakout & above_ma).fillna(False)

    exit_trailing = close < donchian_low_exit
    exit_ma = close < ma

    in_position = np.zeros(len(df), dtype=bool)
    hard_stop_level = np.full(len(df), np.nan)
    exits = np.zeros(len(df), dtype=bool)

    entries_arr = entries.to_numpy()
    exit_trailing_arr = exit_trailing.fillna(False).to_numpy()
    exit_ma_arr = exit_ma.fillna(False).to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    atr_mult_val = atr_mult

    holding = False
    stop_level = np.nan

    for i in range(len(df)):
        if holding:
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            hit_exit = exit_trailing_arr[i] or exit_ma_arr[i] or hit_stop
            if hit_exit:
                exits[i] = True
                holding = False
                stop_level = np.nan
        else:
            if entries_arr[i]:
                holding = True
                if not np.isnan(atr_arr[i]):
                    stop_level = close_arr[i] - atr_mult_val * atr_arr[i]
                else:
                    stop_level = np.nan

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series