import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_win": (20, 150, "int"),
    "vol_pct_max": (0.80, 0.98, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, vol_win, vol_pct_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    ret_spread = spread.diff()
    vol = ret_spread.rolling(vol_win, min_periods=vol_win).std()

    lookback = max(z_win, vol_win) * 10
    vol_rank = vol.rolling(lookback, min_periods=vol_win).rank(pct=True)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["vol"] = vol
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, z_win, z_entry, vol_win, vol_pct_max, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, vol_win, vol_pct_max, hold_max)

    zscore = ind["zscore"]
    vol_rank = ind["vol_rank"]

    valid = zscore.notna() & vol_rank.notna()
    vol_ok = vol_rank < vol_pct_max
    exit_half = z_entry * 0.4

    entradas_largo = valid & vol_ok & (zscore < -z_entry)
    entradas_corto = valid & vol_ok & (zscore > z_entry)

    # Salvaguarda de exclusividad mutua (no deberían coincidir por construcción)
    both = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~both
    entradas_corto = entradas_corto & ~both

    n = len(zscore)
    salidas_largo = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = zscore.values
    entry_long_vals = entradas_largo.values
    entry_short_vals = entradas_corto.values
    exit_long_vals = np.zeros(n, dtype=bool)
    exit_short_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        z_ok = not (isinstance(z, float) and math.isnan(z))

        if in_long:
            bars_in_pos += 1
            should_exit = (z_ok and abs(z) < exit_half) or (bars_in_pos >= hold_max)
            if should_exit:
                exit_long_vals[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            should_exit = (z_ok and abs(z) < exit_half) or (bars_in_pos >= hold_max)
            if should_exit:
                exit_short_vals[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entry_long_vals[i]:
                in_long = True
                bars_in_pos = 0
            elif entry_short_vals[i]:
                in_short = True
                bars_in_pos = 0

    salidas_largo = pd.Series(exit_long_vals, index=zscore.index)
    salidas_corto = pd.Series(exit_short_vals, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto