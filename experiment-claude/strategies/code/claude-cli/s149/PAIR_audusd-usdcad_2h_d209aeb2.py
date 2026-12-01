import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_lookback_mult": (2, 6, "int"),
}


def _spread_stats(df_a, df_b, lookback, vol_lookback_mult):
    log_a = np.log(df_a["close"])
    log_b = -np.log(df_b["close"])

    spread = log_a + log_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    vol_window = lookback * vol_lookback_mult
    std_median = std.rolling(window=vol_window, min_periods=vol_window).median()

    return spread, mean, std, z, std_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback_mult):
    spread, mean, std, z, std_median = _spread_stats(
        df_a, df_b, lookback, vol_lookback_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_audusd"] = np.log(df_a["close"])
    out["log_usdcad_inv"] = -np.log(df_b["close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_median"] = std_median
    out["dispersion_live"] = std > std_median

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback_mult):
    spread, mean, std, z, std_median = _spread_stats(
        df_a, df_b, lookback, vol_lookback_mult
    )

    valid = z.notna() & std_median.notna()
    dispersion_live = (std > std_median) & valid

    entries_long = (z < -z_entry) & dispersion_live
    entries_short = (z > z_entry) & dispersion_live

    exit_by_reversion = z.abs() < z_exit

    n = len(df_a)
    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    exit_rev_arr = exit_by_reversion.fillna(False).to_numpy()
    valid_arr = valid.to_numpy()

    exits_long = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)
    final_entries_long = np.zeros(n, dtype=bool)
    final_entries_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    for i in range(n):
        if not valid_arr[i]:
            if position != 0:
                bars_in_position += 1
                if bars_in_position >= hold_max:
                    if position == 1:
                        exits_long[i] = True
                    else:
                        exits_short[i] = True
                    position = 0
                    bars_in_position = 0
            continue

        if position == 0:
            if entries_long_arr[i]:
                final_entries_long[i] = True
                position = 1
                bars_in_position = 0
            elif entries_short_arr[i]:
                final_entries_short[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if exit_rev_arr[i] or bars_in_position >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if exit_rev_arr[i] or bars_in_position >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_position = 0

    idx = df_a.index
    entradas_largo = pd.Series(final_entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(final_entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto