import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 480, "int"),
    "dd_min": (0.06, 0.18, "float"),
    "donchian_len": (20, 80, "int"),
    "atr_mult": (2.0, 6.0, "float"),
    "max_hold": (30, 240, "int"),
}


def indicators(df, lookback, dd_min, donchian_len, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max_high = high.rolling(lookback, min_periods=1).max()
    dd = 1.0 - close / roll_max_high

    purged = (dd >= dd_min).rolling(lookback, min_periods=1).max().astype(bool)

    donchian_high = high.rolling(donchian_len, min_periods=donchian_len).max()
    donchian_high_prev = donchian_high.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(donchian_len, min_periods=donchian_len).mean()

    out = pd.DataFrame(index=df.index)
    out["dd"] = dd
    out["purged"] = purged.astype(float)
    out["donchian_high_prev"] = donchian_high_prev
    out["atr"] = atr
    return out


def generate_signals(df, lookback, dd_min, donchian_len, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max_high = high.rolling(lookback, min_periods=1).max()
    dd = 1.0 - close / roll_max_high
    purged_flag = (dd >= dd_min)
    purged = purged_flag.rolling(lookback, min_periods=1).max().astype(bool)

    donchian_high = high.rolling(donchian_len, min_periods=donchian_len).max()
    donchian_high_prev = donchian_high.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(donchian_len, min_periods=donchian_len).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    purged_vals = purged.values
    donchian_prev_vals = donchian_high_prev.values
    atr_vals = atr.values

    in_position = False
    purge_available = False
    entry_bar = -1
    max_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if purged_vals[i]:
                purge_available = True

            c = close_vals[i]
            dprev = donchian_prev_vals[i]
            if (
                purge_available
                and not np.isnan(dprev)
                and c > dprev
            ):
                entries.iloc[i] = True
                in_position = True
                purge_available = False
                entry_bar = i
                max_close_since_entry = c
        else:
            c = close_vals[i]
            if c > max_close_since_entry:
                max_close_since_entry = c

            a = atr_vals[i]
            stop_hit = False
            if not np.isnan(a):
                stop_level = max_close_since_entry - atr_mult * a
                if c < stop_level:
                    stop_hit = True

            bars_held = i - entry_bar
            time_exit = bars_held >= max_hold

            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = -np.inf

    return entries, exits