import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 120, "int"),
    "pull_n": (10, 40, "int"),
    "dip_atr": (0.3, 2.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, pull_n, dip_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_prev = sma_slow.shift(ma_slow)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    pull_high = high.rolling(pull_n).max().shift(1)
    dip_floor = sma_fast - dip_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["atr14"] = atr14
    out["pull_high"] = pull_high
    out["dip_floor"] = dip_floor
    return out


def generate_signals(df, ma_fast, ma_slow, pull_n, dip_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_fast, ma_slow, pull_n, dip_atr, hold_max)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    sma_slow_prev = ind["sma_slow_prev"]
    pull_high = ind["pull_high"]
    dip_floor = ind["dip_floor"]

    structure_up = (sma_fast > sma_slow) & (sma_slow > sma_slow_prev)
    shallow_pullback = (close < pull_high) & (close > dip_floor)
    turning_up = close > open_

    entries_raw = structure_up & shallow_pullback & turning_up
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_pull_high = np.nan

    close_vals = close.values
    sma_slow_vals = sma_slow.values
    pull_high_vals = pull_high.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_pull_high = pull_high_vals[i]
        else:
            bars_in_trade += 1
            c = close_vals[i]
            ss = sma_slow_vals[i]

            exit_now = False
            if not np.isnan(entry_pull_high) and c > entry_pull_high:
                exit_now = True
            if not exit_now and not np.isnan(ss) and c < ss:
                exit_now = True
            if not exit_now and bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_pull_high = np.nan

    return entries, exits