import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (7, 12, "int"),
    "thr_w": (1.2, 2.4, "float"),
    "exit_w": (-0.4, 0.6, "float"),
}


def _welch_t(df, k):
    log_ret = np.log(df["close"] / df["close"].shift(1))

    r = log_ret.to_numpy()
    n = len(r)
    t_w = np.full(n, np.nan)
    mean_a = np.full(n, np.nan)

    for i in range(2 * k, n):
        block_a = r[i - k + 1:i + 1]
        block_b = r[i - 2 * k + 1:i - k + 1]

        if np.any(np.isnan(block_a)) or np.any(np.isnan(block_b)):
            continue

        mean_a_v = block_a.mean()
        mean_b_v = block_b.mean()
        var_a = block_a.var(ddof=1)
        var_b = block_b.var(ddof=1)

        denom = math.sqrt(var_a / k + var_b / k)
        if denom == 0 or np.isnan(denom):
            continue

        t_w[i] = (mean_a_v - mean_b_v) / denom
        mean_a[i] = mean_a_v

    return (
        pd.Series(t_w, index=df.index),
        pd.Series(mean_a, index=df.index),
    )


def indicators(df, k, thr_w, exit_w):
    t_w, mean_a = _welch_t(df, k)
    out = pd.DataFrame(index=df.index)
    out["t_w"] = t_w
    out["mean_a"] = mean_a
    return out


def generate_signals(df, k, thr_w, exit_w):
    t_w, mean_a = _welch_t(df, k)

    close_hour = pd.Series(df.index, index=df.index).apply(lambda ts: ts.hour)
    not_midnight = close_hour != 0

    raw_entry = (t_w >= thr_w) & (mean_a > 0) & not_midnight

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_hold = 2 * k

    in_position = False
    entry_idx = -1
    pending_exit = False

    t_w_vals = t_w.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    not_midnight_vals = not_midnight.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
        else:
            tw_i = t_w_vals[i]
            exit_signal = pending_exit or (not np.isnan(tw_i) and tw_i <= exit_w)
            time_exit = (i - entry_idx) >= max_hold

            if exit_signal or time_exit:
                if not_midnight_vals[i]:
                    exits.iat[i] = True
                    in_position = False
                    pending_exit = False
                else:
                    pending_exit = True

    return entries, exits