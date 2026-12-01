import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "vol_k": (1.0, 3.0, "float"),
    "exit_ma": (5, 30, "int"),
    "m_stop": (5, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_break, vol_k, exit_ma, m_stop, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(n_break).max()
    prior_low = low.shift(1).rolling(m_stop).min()

    vol_avg50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_avg50

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    exit_ma_series = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["exit_ma"] = exit_ma_series
    return out


def generate_signals(df, n_break, vol_k, exit_ma, m_stop, hold_max):
    ind = indicators(df, n_break, vol_k, exit_ma, m_stop, hold_max)
    close = df["close"]

    breakout = close > ind["prior_high"]
    vol_confirm = ind["vol_ratio"] > vol_k
    upper_third = ind["close_pos"] >= (2.0 / 3.0)

    entries = breakout & vol_confirm & upper_third
    entries = entries.fillna(False)

    ma_exit = close < ind["exit_ma"]
    stop_exit = close < ind["prior_low"]

    exits_raw = (ma_exit | stop_exit).fillna(False)

    entries_vals = entries.values
    exits_raw_vals = exits_raw.values
    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_raw_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits