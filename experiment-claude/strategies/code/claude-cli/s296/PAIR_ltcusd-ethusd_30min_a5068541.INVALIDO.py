import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a).diff()
    log_ret_b = np.log(close_b).diff()

    cum_a = log_ret_a.rolling(lookback).sum()
    cum_b = log_ret_b.rolling(lookback).sum()

    spread = cum_a - cum_b
    spread_mean = spread.rolling(lookback).mean().shift(1)
    spread_std = spread.rolling(lookback).std().shift(1)

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    short_win = max(int(lookback // 4), 2)
    vol_combined = df_a["volume"] + df_b["volume"]
    vol_short = vol_combined.rolling(short_win).sum()
    vol_avg = vol_combined.rolling(lookback).mean().shift(1)
    vol_ratio = vol_short / vol_avg.replace(0.0, np.nan)

    return spread, spread_mean, spread_std, z, vol_ratio


def indicators(df_a, df_b, lookback, z_entrada, z_salida, vol_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, spread_mean, spread_std, z, vol_ratio = _spread_stats(df_a, df_b, lookback)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, vol_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    _, _, _, z, vol_ratio = _spread_stats(df_a, df_b, lookback)

    n = len(idx)
    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    raw_long_entry = (z_vals < -z_entrada) & (vol_vals > vol_mult)
    raw_short_entry = (z_vals > z_entrada) & (vol_vals > vol_mult)
    long_exit_cond = z_vals > -z_salida
    short_exit_cond = z_vals < z_salida

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    for i in range(n):
        if np.isnan(z_vals[i]) or np.isnan(vol_vals[i]):
            continue

        if position == 0:
            if raw_long_entry[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif raw_short_entry[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if long_exit_cond[i] or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if short_exit_cond[i] or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto