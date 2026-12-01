import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_pos": (6, 40, "int"),
    "thr_pos": (0.50, 0.68, "float"),
    "hold_max": (20, 70, "int"),
    "w_exit": (4, 20, "int"),
}


def indicators(df, w_pos, thr_pos, hold_max, w_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    pos = (close - low) / rng.replace(0.0, np.nan)
    pos = pos.fillna(0.5)
    pos = pos.clip(lower=0.0, upper=1.0)

    a = pos.rolling(window=w_pos, min_periods=w_pos).mean()
    exit_ma = close.rolling(window=w_exit, min_periods=w_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["pos"] = pos
    out["A"] = a
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, w_pos, thr_pos, hold_max, w_exit):
    ind = indicators(df, w_pos, thr_pos, hold_max, w_exit)
    a = ind["A"]
    exit_ma = ind["exit_ma"]
    close = df["close"]

    a_prev = a.shift(1)

    hour = pd.Series(df.index, index=df.index).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else pd.Timestamp(ts).hour
    )
    not_midnight = hour != 0

    cross_up = (a >= thr_pos) & (a_prev < thr_pos) & a.notna() & a_prev.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    exit_ma_vals = exit_ma.to_numpy()
    cross_up_vals = cross_up.to_numpy()
    not_midnight_vals = not_midnight.to_numpy()

    in_position = False
    entry_idx = -1
    pending_exit = False

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if pending_exit:
            exits_vals[i] = True
            in_position = False
            pending_exit = False
            entry_idx = -1
            continue

        if in_position:
            exit_cond_a = (not np.isnan(exit_ma_vals[i])) and (close_vals[i] < exit_ma_vals[i])
            exit_cond_b = (i - entry_idx) >= hold_max
            if exit_cond_a or exit_cond_b:
                if not_midnight_vals[i]:
                    exits_vals[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    pending_exit = True
            continue

        if (not in_position) and cross_up_vals[i] and not_midnight_vals[i]:
            entries_vals[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits