import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (8, 60, "int"),
    "p": (0.03, 0.35, "float"),
    "hold": (15, 70, "int"),
}


def indicators(df, n, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    valid = rng > 0

    pos = pd.Series(np.nan, index=df.index)
    pos[valid] = (close[valid] - low[valid]) / rng[valid]

    bajo = pd.Series(np.nan, index=df.index)
    bajo[valid] = (pos[valid] < 0.33).astype(float)

    valid_f = valid.astype(float)
    bajo_filled = bajo.fillna(0.0)

    valid_count = valid_f.rolling(window=n, min_periods=1).sum()
    bajo_sum = bajo_filled.rolling(window=n, min_periods=1).sum()

    S = pd.Series(np.nan, index=df.index)
    has_valid = valid_count > 0
    S[has_valid] = bajo_sum[has_valid] / valid_count[has_valid]

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["bajo"] = bajo
    out["valid_count"] = valid_count
    out["S"] = S

    return out


def generate_signals(df, n, p, hold):
    ind = indicators(df, n, p, hold)
    S = ind["S"]

    window = 500
    q = S.rolling(window=window, min_periods=window).quantile(1.0 - p)
    q_prev = q.shift(1)
    S_prev_window_ok = pd.Series(
        np.arange(len(df)) >= window, index=df.index
    )

    raw_signal = (S >= q_prev) & S.notna() & q_prev.notna() & S_prev_window_ok

    is_midnight = df.index.hour == 0

    n_rows = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n_rows):
        if in_position:
            exit_due_idx = entry_idx + hold
            if i >= exit_due_idx:
                if is_midnight[i]:
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    continue
            # still check if we are waiting due to postponed midnight
        if in_position:
            continue

        if raw_signal.iloc[i]:
            if is_midnight[i]:
                continue
            entries.iloc[i] = True
            in_position = True
            entry_idx = i

    return entries, exits