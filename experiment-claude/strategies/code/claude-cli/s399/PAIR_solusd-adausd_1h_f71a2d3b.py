import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 220, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (12, 220, "int"),
}


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    ratio = (close_a.reindex(idx) / close_b.reindex(idx)).astype(float)

    mean = ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = ratio.rolling(window=z_len, min_periods=z_len).std()

    min_std = ratio.rolling(window=z_len, min_periods=z_len).mean() * 1e-8
    valid_std = std.where(std > min_std.abs())

    zscore = (ratio - mean) / valid_std

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        finite = np.isfinite(zi)

        if position == 0:
            if finite and zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif finite and zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            should_exit = False
            if finite and zi >= -z_exit:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            elif not finite:
                should_exit = True

            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = False
            if finite and zi <= z_exit:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            elif not finite:
                should_exit = True

            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short