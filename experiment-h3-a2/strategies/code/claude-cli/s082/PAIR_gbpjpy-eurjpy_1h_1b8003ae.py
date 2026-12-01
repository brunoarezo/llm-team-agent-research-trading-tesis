import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_window": (10, 40, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_window, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    r_mean = r.rolling(lookback, min_periods=lookback).mean()
    r_std = r.rolling(lookback, min_periods=lookback).std()
    z = (r - r_mean) / r_std.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    realized_vol = ret_a.rolling(vol_window, min_periods=vol_window).std()
    vol_median = realized_vol.rolling(250, min_periods=vol_window).median()
    high_vol = realized_vol > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["high_vol"] = high_vol
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_window, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, vol_window, hold_max)

    # Usar solo información hasta la barra anterior (cierre confirmado).
    z_prev = ind["z"].shift(1)
    high_vol_prev = ind["high_vol"].shift(1)

    idx = df_a.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_valid = z_prev.notna() & high_vol_prev.notna()
    z_vals = z_prev.to_numpy()
    hv_vals = high_vol_prev.to_numpy(dtype=object)
    valid_vals = z_valid.to_numpy()

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_position = 0

    e_long = np.zeros(len(idx), dtype=bool)
    x_long = np.zeros(len(idx), dtype=bool)
    e_short = np.zeros(len(idx), dtype=bool)
    x_short = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            bars_in_position = bars_in_position + 1 if position != 0 else 0
            continue

        zv = z_vals[i]
        hv = bool(hv_vals[i]) if hv_vals[i] is not None else False

        if position == 1:
            bars_in_position += 1
            if abs(zv) < exit_z or bars_in_position >= hold_max:
                x_long[i] = True
                position = 0
                bars_in_position = 0
            continue

        if position == -1:
            bars_in_position += 1
            if abs(zv) < exit_z or bars_in_position >= hold_max:
                x_short[i] = True
                position = 0
                bars_in_position = 0
            continue

        # position == 0: buscar entrada
        if hv and zv < -entry_z:
            e_long[i] = True
            position = 1
            bars_in_position = 0
        elif hv and zv > entry_z:
            e_short[i] = True
            position = -1
            bars_in_position = 0

    entries_long = pd.Series(e_long, index=idx)
    exits_long = pd.Series(x_long, index=idx)
    entries_short = pd.Series(e_short, index=idx)
    exits_short = pd.Series(x_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short