import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_reg": (60, 250, "int"),
    "n_pb": (3, 20, "int"),
    "tol": (0.0, 0.02, "float"),
    "n_hold": (2, 15, "int"),
    "sess_start": (0, 12, "int"),
}


def _session_hour_mask(index, sess_start):
    sess_end = (sess_start + 12) % 24
    hours = index.hour
    if sess_start < sess_end:
        return (hours >= sess_start) & (hours < sess_end)
    else:
        return (hours >= sess_start) | (hours < sess_end)


def indicators(df, n_reg, n_pb, tol, n_hold, sess_start):
    close = df["close"]
    low = df["low"]

    sma_reg = close.rolling(n_reg, min_periods=n_reg).mean()

    prev_low_min = low.shift(1).rolling(n_pb, min_periods=n_pb).min()
    prev_high_max = df["high"].shift(1).rolling(n_pb, min_periods=n_pb).max()

    pullback_threshold = prev_low_min * (1.0 + tol)

    regime_up = (close > sma_reg).astype(float)
    pullback_gap = (pullback_threshold - close)

    sess_mask = _session_hour_mask(df.index, sess_start).astype(float)

    out = pd.DataFrame(
        {
            "sma_reg": sma_reg,
            "prev_low_min": prev_low_min,
            "prev_high_max": prev_high_max,
            "pullback_threshold": pullback_threshold,
            "regime_up": regime_up,
            "pullback_gap": pullback_gap,
            "session_mask": sess_mask,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_reg, n_pb, tol, n_hold, sess_start):
    close = df["close"]
    ind = indicators(df, n_reg, n_pb, tol, n_hold, sess_start)

    regime_ok = ind["regime_up"] > 0.5
    pullback_ok = close < ind["pullback_threshold"]
    session_ok = ind["session_mask"] > 0.5

    valid = ind["sma_reg"].notna() & ind["prev_low_min"].notna() & ind["prev_high_max"].notna()

    entries = regime_ok & pullback_ok & session_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = close.values
    prev_high_vals = ind["prev_high_max"].values

    for i in entry_idx:
        target_time_exit = min(i + n_hold, n - 1)
        exit_pos = target_time_exit
        for j in range(i + 1, min(i + n_hold, n - 1) + 1):
            if not np.isnan(prev_high_vals[i]) and close_vals[j] > prev_high_vals[i]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits