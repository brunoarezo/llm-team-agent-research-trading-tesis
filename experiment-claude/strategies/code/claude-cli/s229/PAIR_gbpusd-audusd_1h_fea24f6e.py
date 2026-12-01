import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_cap": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    vol_n = z_window
    rolling_vol = spread.rolling(vol_n, min_periods=vol_n).std()
    median_vol = rolling_vol.rolling(z_window, min_periods=z_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["rolling_vol"] = rolling_vol
    out["median_vol"] = median_vol
    out["vol_expanding"] = rolling_vol >= (vol_cap * median_vol)

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_cap, hold_max)
    z = ind["z"]
    vol_expanding = ind["vol_expanding"].fillna(True)

    valid = z.notna()

    cheap = valid & (z < -z_entry) & (~vol_expanding)
    expensive = valid & (z > z_entry) & (~vol_expanding)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if cheap_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (zi > -z_exit) or (bars_in_pos >= hold_max):
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (zi < z_exit) or (bars_in_pos >= hold_max):
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short