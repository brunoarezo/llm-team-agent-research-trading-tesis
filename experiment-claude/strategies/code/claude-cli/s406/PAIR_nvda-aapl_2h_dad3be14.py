import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 90, "int"),
    "z_entry": (1.0, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "vol_len": (10, 40, "int"),
    "hold_max": (6, 30, "int"),
}


def _log_ratio_stats(df_a, df_b, z_len, vol_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].sort_index()
    close_b = close_b.loc[idx].sort_index()

    log_ratio = np.log(close_a / close_b)

    sma = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    z = (log_ratio - sma) / std.replace(0.0, np.nan)

    ratio_change = log_ratio.diff()
    resid_vol = ratio_change.rolling(window=vol_len, min_periods=vol_len).std()
    resid_vol_median = resid_vol.rolling(window=250, min_periods=250).median()

    return log_ratio, sma, std, z, resid_vol, resid_vol_median


def indicators(df_a, df_b, z_len, z_entry, z_exit, vol_len, hold_max):
    log_ratio, sma, std, z, resid_vol, resid_vol_median = _log_ratio_stats(
        df_a, df_b, z_len, vol_len
    )

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["resid_vol"] = resid_vol
    out["resid_vol_median"] = resid_vol_median
    out["vol_regime_high"] = resid_vol > resid_vol_median

    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, vol_len, hold_max):
    log_ratio, sma, std, z, resid_vol, resid_vol_median = _log_ratio_stats(
        df_a, df_b, z_len, vol_len
    )

    idx = z.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_high = (resid_vol > resid_vol_median).to_numpy()
    valid = ~np.isnan(z_vals) & ~np.isnan(resid_vol.to_numpy()) & ~np.isnan(
        resid_vol_median.to_numpy()
    )

    long_e = np.zeros(n, dtype=bool)
    long_x = np.zeros(n, dtype=bool)
    short_e = np.zeros(n, dtype=bool)
    short_x = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        hi_vol = vol_high[i]

        if position == 0:
            if zi < -z_entry and hi_vol:
                long_e[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and hi_vol:
                short_e[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                long_x[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                short_x[i] = True
                position = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_e, index=idx)
    long_exits = pd.Series(long_x, index=idx)
    short_entries = pd.Series(short_e, index=idx)
    short_exits = pd.Series(short_x, index=idx)

    return long_entries, long_exits, short_entries, short_exits