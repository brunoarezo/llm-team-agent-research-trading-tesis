import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (60, 200, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "z_stop": (3.5, 4.5, "float"),
    "hold_max": (12, 48, "int"),
}


def _compute(df_a, df_b, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a / close_b)
    mean = s.rolling(z_window, min_periods=z_window).mean()
    std = s.rolling(z_window, min_periods=z_window).std()
    std_safe = std.where(std > 0)
    z = (s - mean) / std_safe

    std_median = std_safe.rolling(500, min_periods=1).median()
    vol_ok = std_safe < std_median

    return s, mean, std_safe, z, vol_ok


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s, mean, std, z, vol_ok = _compute(df_a, df_b, z_window)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["vol_regime_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s, mean, std, z, vol_ok = _compute(df_a, df_b, z_window)

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()
    valid = ~np.isnan(z_vals)

    in_position = False
    bars_held = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if in_position:
                bars_held += 1
            continue

        zi = z_vals[i]
        voli = bool(vol_vals[i]) if not np.isnan(vol_vals[i]) else False

        if in_position:
            bars_held += 1
            exit_now = (zi > -z_exit) or (bars_held >= hold_max) or (zi < -z_stop)
            if exit_now:
                xl[i] = True
                in_position = False
                bars_held = 0
        else:
            if (zi < -z_entry) and voli:
                el[i] = True
                in_position = True
                bars_held = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    # No se opera el lado caro del spread: cortos permanecen siempre en False
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    return entries_long, exits_long, entries_short, exits_short