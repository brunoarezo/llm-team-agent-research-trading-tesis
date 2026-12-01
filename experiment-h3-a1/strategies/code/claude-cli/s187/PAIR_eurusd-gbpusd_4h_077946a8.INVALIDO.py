import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),     # ventana para la media móvil del spread s
    "vol_n": (10, 60, "int"),         # ventana para la volatilidad del residuo (std de ds)
    "entry_z": (1.0, 3.0, "float"),   # umbral de entrada en z-score
    "vol_cap": (1.5, 4.0, "float"),   # múltiplo máximo de la mediana de sigma (250 barras) permitido para operar
    "hold_max": (5, 60, "int"),       # barras máximas en posición antes de salida forzada
}


def _compute_core(df_a, df_b, lookback, vol_n, entry_z, vol_cap, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)
    ds = s.diff()

    sigma = ds.rolling(window=vol_n, min_periods=vol_n).std()
    mean_s = s.rolling(window=lookback, min_periods=lookback).mean()

    denom = sigma * math.sqrt(lookback)
    z = (s - mean_s) / denom.replace(0.0, np.nan)

    sigma_median = sigma.rolling(window=250, min_periods=vol_n).median()
    vol_ratio = sigma / sigma_median.replace(0.0, np.nan)
    regime_ok = vol_ratio <= vol_cap

    return idx, s, ds, sigma, mean_s, z, sigma_median, vol_ratio, regime_ok


def indicators(df_a, df_b, lookback, vol_n, entry_z, vol_cap, hold_max):
    idx, s, ds, sigma, mean_s, z, sigma_median, vol_ratio, regime_ok = _compute_core(
        df_a, df_b, lookback, vol_n, entry_z, vol_cap, hold_max
    )

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["ds"] = ds
    out["mean_s"] = mean_s
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_median"] = sigma_median
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = regime_ok.astype(bool)
    return out


def generate_signals(df_a, df_b, lookback, vol_n, entry_z, vol_cap, hold_max):
    idx, s, ds, sigma, mean_s, z, sigma_median, vol_ratio, regime_ok = _compute_core(
        df_a, df_b, lookback, vol_n, entry_z, vol_cap, hold_max
    )

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    position = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        exited_this_bar = False

        if position == 1:
            bars_held += 1
            if zi >= 0.0 or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True
        elif position == -1:
            bars_held += 1
            if zi <= 0.0 or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            ri = regime_vals[i]
            if bool(ri):
                if zi < -entry_z:
                    entries_long[i] = True
                    position = 1
                    bars_held = 0
                elif zi > entry_z:
                    entries_short[i] = True
                    position = -1
                    bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short