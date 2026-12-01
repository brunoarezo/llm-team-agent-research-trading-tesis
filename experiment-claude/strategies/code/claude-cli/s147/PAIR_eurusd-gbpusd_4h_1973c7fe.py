import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "min_crosses": (2, 25, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, min_crosses, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std()
    std_safe = std.where(std > 0)
    zscore = (log_ratio - mean) / std_safe

    dev = log_ratio - mean
    sign = np.sign(dev)
    sign_prev = sign.shift(1)
    crossed = ((sign != sign_prev) & sign.notna() & sign_prev.notna()).astype(float)
    n_crosses = crossed.rolling(window=z_n, min_periods=z_n).sum()

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "n_crosses": n_crosses,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, min_crosses, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, min_crosses, hold_max)
    idx = ind.index

    zscore = ind["zscore"]
    n_crosses = ind["n_crosses"]

    valid = zscore.notna() & n_crosses.notna()
    entry_long_cond = valid & (zscore < -z_entry) & (n_crosses >= min_crosses)
    entry_short_cond = valid & (zscore > z_entry) & (n_crosses >= min_crosses)
    exit_z_cond = valid & (zscore.abs() <= z_exit)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in idx:
        if position == 0:
            if bool(entry_long_cond.loc[t]):
                entries_long.loc[t] = True
                position = 1
                bars_held = 0
            elif bool(entry_short_cond.loc[t]):
                entries_short.loc[t] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if bool(exit_z_cond.loc[t]) or bars_held >= hold_max:
                exits_long.loc[t] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if bool(exit_z_cond.loc[t]) or bars_held >= hold_max:
                exits_short.loc[t] = True
                position = 0
                bars_held = 0

    entries_long = entries_long.reindex(df_a.index, fill_value=False)
    exits_long = exits_long.reindex(df_a.index, fill_value=False)
    entries_short = entries_short.reindex(df_a.index, fill_value=False)
    exits_short = exits_short.reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short