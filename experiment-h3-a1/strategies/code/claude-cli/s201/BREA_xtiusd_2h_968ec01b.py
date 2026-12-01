import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 40, "int"),
    "n_exit": (5, 25, "int"),
    "mult_tick": (1.0, 3.0, "float"),
    "ma_len": (10, 60, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_break, n_exit, mult_tick, ma_len, hold_max):
    close = df["close"]
    volume = df["volume"]

    prior_high = close.shift(1).rolling(window=n_break, min_periods=n_break).max()
    prior_low = close.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    tick_avg = volume.rolling(window=50, min_periods=50).mean()
    tick_ratio = volume / tick_avg

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["tick_avg"] = tick_avg
    out["tick_ratio"] = tick_ratio
    out["ma"] = ma
    out["breakout_gap"] = close - prior_high
    out["ma_gap"] = close - ma
    return out


def generate_signals(df, n_break, n_exit, mult_tick, ma_len, hold_max):
    close = df["close"]

    ind = indicators(df, n_break, n_exit, mult_tick, ma_len, hold_max)

    breakout = close > ind["prior_high"]
    tick_accel = ind["tick_ratio"] > mult_tick
    above_ma = close > ind["ma"]

    entries_raw = breakout & tick_accel & above_ma
    entries_raw = entries_raw.fillna(False)

    exit_break = close < ind["prior_low"]
    exit_break = exit_break.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    exit_break_arr = exit_break.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_break_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits