import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (20, 60, "int"),
    "m_trend": (100, 300, "int"),
    "exit_divisor": (1.5, 3.0, "float"),
    "hold_max": (30, 100, "int"),
}


def indicators(df, n_breakout, m_trend, exit_divisor, hold_max):
    close = df["close"]

    prior_high = df["high"].shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()

    n_exit = max(2, int(round(n_breakout / exit_divisor)))
    prior_low_exit = df["low"].shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    sma_trend = close.rolling(window=m_trend, min_periods=m_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high_n"] = prior_high
    out["prior_low_exit"] = prior_low_exit
    out["sma_trend"] = sma_trend
    out["close"] = close
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_breakout, m_trend, exit_divisor, hold_max):
    close = df["close"]

    ind = indicators(df, n_breakout, m_trend, exit_divisor, hold_max)
    prior_high_n = ind["prior_high_n"]
    prior_low_exit = ind["prior_low_exit"]
    sma_trend = ind["sma_trend"]

    valid = prior_high_n.notna() & sma_trend.notna() & prior_low_exit.notna()

    entries_raw = (close > prior_high_n) & (close > sma_trend) & valid
    exit_signal_raw = ((close < prior_low_exit) | (close < sma_trend)) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal_raw.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits