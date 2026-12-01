import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (3, 15, "int"),
    "slow": (20, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast, slow, hold_max):
    close = df["close"]
    low = df["low"]

    sma_fast = close.rolling(window=fast, min_periods=fast).mean()
    sma_slow = close.rolling(window=slow, min_periods=slow).mean()
    sma_slow_ref = sma_slow.shift(slow)
    lowest_slow = low.rolling(window=slow, min_periods=slow).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_ref"] = sma_slow_ref
    out["lowest_slow"] = lowest_slow
    out["slow_trend_up"] = sma_slow > sma_slow_ref
    out["pullback_to_fast"] = close <= sma_fast
    out["above_slow"] = close > sma_slow
    out["structure_intact"] = close > lowest_slow
    return out


def generate_signals(df, fast, slow, hold_max):
    close = df["close"]
    ind = indicators(df, fast, slow, hold_max)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    entries_raw = (
        ind["slow_trend_up"]
        & ind["above_slow"]
        & ind["pullback_to_fast"]
        & ind["structure_intact"]
    )

    valid = sma_fast.notna() & sma_slow.notna() & ind["sma_slow_ref"].notna() & ind["lowest_slow"].notna()
    entries = (entries_raw & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_fast_vals = sma_fast.values
    sma_slow_vals = sma_slow.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            f = sma_fast_vals[i]
            s = sma_slow_vals[i]

            cond_exit = False
            if not np.isnan(f) and c > f:
                cond_exit = True
            elif not np.isnan(s) and c < s:
                cond_exit = True
            elif bars_in_trade >= hold_max:
                cond_exit = True

            if cond_exit:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits