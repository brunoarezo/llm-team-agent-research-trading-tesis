import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (30, 120, "int"),
    "ma_fast": (10, 60, "int"),
    "ma_slow": (60, 250, "int"),
    "max_hold": (100, 500, "int"),
}


def indicators(df, lookback_bars, ma_fast, ma_slow, max_hold):
    close = df["close"]

    roc = close.pct_change(lookback_bars)
    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["roc"] = roc
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["close_above_slow"] = close > slow_ma
    out["fast_above_slow"] = fast_ma > slow_ma
    out["close_below_fast"] = close < fast_ma

    return out


def generate_signals(df, lookback_bars, ma_fast, ma_slow, max_hold):
    close = df["close"]

    roc = close.pct_change(lookback_bars)
    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    cond_roc = roc > 0
    cond_close_above_slow = close > slow_ma
    cond_fast_above_slow = fast_ma > slow_ma

    trend_ok = cond_roc & cond_close_above_slow & cond_fast_above_slow
    trend_ok_prev = trend_ok.shift(1).fillna(False)

    entries = trend_ok & (~trend_ok_prev)
    entries = entries.fillna(False)

    exit_ma = close < fast_ma
    exit_ma = exit_ma.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_idx = np.flatnonzero(entries.to_numpy())
    exit_ma_np = exit_ma.to_numpy()

    in_position = False
    bars_in_pos = 0
    entry_pointer = 0
    entries_set = set(entries_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entries_set:
                in_position = True
                bars_in_pos = 0
            continue

        bars_in_pos += 1

        if exit_ma_np[i] or bars_in_pos >= max_hold:
            exits.iloc[i] = True
            in_position = False
            bars_in_pos = 0

    return entries, exits