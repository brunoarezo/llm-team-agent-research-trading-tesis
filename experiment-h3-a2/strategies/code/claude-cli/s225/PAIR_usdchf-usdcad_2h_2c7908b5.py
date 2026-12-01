import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_lookback_mult": (2, 6, "int"),
    "hold_max": (10, 200, "int"),
}


def _spread_stats(df_a, df_b, lookback, vol_lookback_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - mean) / std

    vol_window = int(lookback * vol_lookback_mult)
    std_median = std.rolling(vol_window, min_periods=vol_window).median()

    return spread, mean, std, z, std_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_lookback_mult, hold_max):
    spread, mean, std, z, std_median = _spread_stats(
        df_a, df_b, lookback, vol_lookback_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median"] = std_median
    out["vol_expanded"] = std > std_median
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_lookback_mult, hold_max):
    spread, mean, std, z, std_median = _spread_stats(
        df_a, df_b, lookback, vol_lookback_mult
    )

    n = len(df_a)
    idx = df_a.index

    z_valid = z.notna() & std_median.notna()
    vol_expanded = (std > std_median) & z_valid

    long_entry_raw = (z < -z_entry) & vol_expanded
    short_entry_raw = (z > z_entry) & vol_expanded
    exit_raw = z.abs() < z_exit

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    long_entry_vals = long_entry_raw.values
    short_entry_vals = short_entry_raw.values
    exit_vals = exit_raw.values
    valid_vals = z_valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if long_entry_vals[i] and not short_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i] and not long_entry_vals[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto