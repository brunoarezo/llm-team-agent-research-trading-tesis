import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 100, "int"),
    "n_mom": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_fast, n_slow, n_mom, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    mom = close.pct_change(periods=n_mom)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["momentum"] = mom
    out["close_above_slow"] = close > sma_slow
    out["fast_above_slow"] = sma_fast > sma_slow
    return out


def generate_signals(df, n_fast, n_slow, n_mom, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    mom = close.pct_change(periods=n_mom)

    valid = sma_fast.notna() & sma_slow.notna() & mom.notna()

    long_condition = (close > sma_slow) & (sma_fast > sma_slow) & (mom > 0) & valid

    exit_condition = ((close < sma_fast) | (mom < 0)) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    idx = df.index
    long_arr = long_condition.to_numpy()
    exit_arr = exit_condition.to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_arr[i]:
            if in_position:
                bars_held += 1
                if bars_held >= hold_max:
                    exits_arr[i] = True
                    in_position = False
                    bars_held = 0
            continue

        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if long_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits