import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "drift_k": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, drift_k, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean_short = spread.rolling(z_n, min_periods=z_n).mean()
    std_short = spread.rolling(z_n, min_periods=z_n).std()

    long_n = 5 * z_n
    mean_long = spread.rolling(long_n, min_periods=long_n).mean()

    z = (spread - mean_short) / std_short

    drift = (mean_short - mean_long).abs()
    anchor_stable = drift < (drift_k * std_short)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_short"] = mean_short
    out["std_short"] = std_short
    out["mean_long"] = mean_long
    out["z"] = z
    out["drift"] = drift
    out["anchor_stable"] = anchor_stable

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, drift_k, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, drift_k, hold_max)
    z = ind["z"]
    anchor_stable = ind["anchor_stable"].fillna(False)

    valid = z.notna()

    raw_long_entry = valid & anchor_stable & (z < -z_in)
    raw_short_entry = valid & anchor_stable & (z > z_in)

    exit_by_zscore = valid & (z.abs() < z_out)
    exit_by_anchor = valid & (~anchor_stable)
    exit_signal = exit_by_zscore | exit_by_anchor

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_signal.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_arr[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_arr[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=z.index)
    exits_long = pd.Series(xl, index=z.index)
    entries_short = pd.Series(es, index=z.index)
    exits_short = pd.Series(xs, index=z.index)

    return entries_long, exits_long, entries_short, exits_short