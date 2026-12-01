import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_win": (6, 40, "int"),
    "long_win": (60, 320, "int"),
    "entry_ratio": (0.5, 1.0, "float"),
    "exit_ratio": (0.9, 1.6, "float"),
    "min_hold": (4, 40, "int"),
}


def indicators(df, short_win, long_win, entry_ratio, exit_ratio, min_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_short = log_ret.rolling(short_win).std()
    rv_long = log_ret.rolling(long_win).std()

    ratio = rv_short / rv_long
    sma_long = close.rolling(long_win).mean()

    out = pd.DataFrame(index=df.index)
    out["rv_short"] = rv_short
    out["rv_long"] = rv_long
    out["ratio"] = ratio
    out["sma_long"] = sma_long
    return out


def generate_signals(df, short_win, long_win, entry_ratio, exit_ratio, min_hold):
    ind = indicators(df, short_win, long_win, entry_ratio, exit_ratio, min_hold)
    close = df["close"]

    ratio = ind["ratio"]
    sma_long = ind["sma_long"]

    prev_ratio = ratio.shift(1)

    valid = ratio.notna() & prev_ratio.notna() & sma_long.notna()

    crossed_down_entry = valid & (prev_ratio >= entry_ratio) & (ratio < entry_ratio)
    trend_ok = close > sma_long

    entries_raw = crossed_down_entry & trend_ok

    crossed_up_exit = valid & (prev_ratio <= exit_ratio) & (ratio > exit_ratio)
    trend_broken = close < sma_long

    exits_raw = crossed_up_exit | trend_broken

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_raw_vals = entries_raw.to_numpy()
    exits_raw_vals = exits_raw.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exits_raw_vals[i] and bars_held >= min_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits