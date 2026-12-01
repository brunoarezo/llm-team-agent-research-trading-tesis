import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (100, 300, "int"),
    "sma_corto": (5, 30, "int"),
    "hold_bars": (3, 30, "int"),
    "exit_high_n": (5, 40, "int"),
}


def indicators(df, sma_largo, sma_corto, hold_bars, exit_high_n):
    close = df["close"]

    sma_largo_line = close.rolling(sma_largo).mean()
    sma_corto_line = close.rolling(sma_corto).mean()
    prev_close = close.shift(1)
    exit_high_line = close.shift(1).rolling(exit_high_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo_line
    out["sma_corto"] = sma_corto_line
    out["prev_close"] = prev_close
    out["exit_high"] = exit_high_line
    return out


def generate_signals(df, sma_largo, sma_corto, hold_bars, exit_high_n):
    close = df["close"]

    ind = indicators(df, sma_largo, sma_corto, hold_bars, exit_high_n)

    regime_ok = close > ind["sma_largo"]
    pullback = close < ind["sma_corto"]
    lower_than_prev = close < ind["prev_close"]

    entries = (regime_ok & pullback & lower_than_prev).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_high_arr = ind["exit_high"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    position_exit_deadline = -1

    entry_set = set(entry_idx.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set:
                in_position = True
                position_exit_deadline = min(i + hold_bars, n - 1)
                # entry bar itself cannot exit on the same bar
            i += 1
            continue
        else:
            # check profit-take: close exceeds high of exit_high_n bars prior to entry
            target = exit_high_arr[i]
            if not np.isnan(target) and close_arr[i] > target:
                exits.iloc[i] = True
                in_position = False
                i += 1
                continue
            if i >= position_exit_deadline:
                exits.iloc[i] = True
                in_position = False
                i += 1
                continue
            i += 1

    return entries, exits