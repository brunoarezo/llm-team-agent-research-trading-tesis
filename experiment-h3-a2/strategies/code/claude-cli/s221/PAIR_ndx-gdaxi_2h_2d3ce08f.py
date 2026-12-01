import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _prep(df_a, df_b, lookback, z_window):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_acum_a = log_a - log_a.shift(lookback)
    ret_acum_b = log_b - log_b.shift(lookback)

    spread = ret_acum_a - ret_acum_b
    mean = spread.rolling(z_window).mean()
    std = spread.rolling(z_window).std()

    z = (spread - mean) / std.replace(0, np.nan)

    return idx, ret_acum_a, ret_acum_b, spread, mean, std, z


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    idx, ret_acum_a, ret_acum_b, spread, mean, std, z = _prep(
        df_a, df_b, lookback, z_window
    )

    out = pd.DataFrame(index=idx)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    idx, ret_acum_a, ret_acum_b, spread, mean, std, z = _prep(
        df_a, df_b, lookback, z_window
    )

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short