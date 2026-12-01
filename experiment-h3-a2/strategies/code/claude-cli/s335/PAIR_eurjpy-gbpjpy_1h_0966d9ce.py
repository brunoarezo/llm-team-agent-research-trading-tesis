import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_cap": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_core(df_a, df_b, lookback, vol_cap):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]

    spread = np.log(close_b) - np.log(close_a)

    sma = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    long_window = 5 * lookback
    std_long = spread.rolling(window=long_window, min_periods=long_window).std()

    z = (spread - sma) / std

    vol_ratio = std / std_long

    return common_index, spread, sma, std, std_long, z, vol_ratio


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_cap, hold_max):
    common_index, spread, sma, std, std_long, z, vol_ratio = _compute_core(
        df_a, df_b, lookback, vol_cap
    )

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["sma"] = sma
    out["std"] = std
    out["std_long"] = std_long
    out["zscore"] = z
    out["vol_ratio"] = vol_ratio
    out["spread_prev"] = spread.shift(1)
    out["regime_ok"] = vol_ratio <= vol_cap

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_cap, hold_max):
    common_index, spread, sma, std, std_long, z, vol_ratio = _compute_core(
        df_a, df_b, lookback, vol_cap
    )

    spread_prev = spread.shift(1)
    regime_ok = (vol_ratio <= vol_cap)

    valid = z.notna() & spread_prev.notna() & vol_ratio.notna()

    turning_up = spread > spread_prev
    turning_down = spread < spread_prev

    raw_entries_long = (z < -z_entry) & turning_up & regime_ok & valid
    raw_entries_short = (z > z_entry) & turning_down & regime_ok & valid

    exit_z = (z.abs() < z_exit) & z.notna()

    n = len(common_index)
    entries_long = pd.Series(False, index=common_index)
    exits_long = pd.Series(False, index=common_index)
    entries_short = pd.Series(False, index=common_index)
    exits_short = pd.Series(False, index=common_index)

    entries_long_arr = raw_entries_long.to_numpy(copy=True)
    entries_short_arr = raw_entries_short.to_numpy(copy=True)
    exit_z_arr = exit_z.to_numpy(copy=True)

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        can_enter_long = entries_long_arr[i]
        can_enter_short = entries_short_arr[i]

        if position == 0:
            if can_enter_long and not can_enter_short:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif can_enter_short and not can_enter_long:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_z_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_z_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=common_index)
    exits_long = pd.Series(xl, index=common_index)
    entries_short = pd.Series(es, index=common_index)
    exits_short = pd.Series(xs, index=common_index)

    return entries_long, exits_long, entries_short, exits_short