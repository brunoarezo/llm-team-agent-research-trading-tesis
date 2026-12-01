import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_pct": (0.5, 0.95, "float"),
}

_VOL_WINDOW = 500  # ventana fija para el percentil de volatilidad del residuo


def _compute_core(df_a, df_b, lookback, vol_pct):
    r = np.log(df_a["close"]) - np.log(df_b["close"])

    # media y desviacion del residuo con datos hasta la barra ANTERIOR
    mean = r.rolling(lookback, min_periods=lookback).mean().shift(1)
    std = r.rolling(lookback, min_periods=lookback).std().shift(1)

    z = (r - mean) / std

    # filtro de regimen: la desviacion actual (ya calculada solo con pasado)
    # no debe estar entre las mas altas de las ultimas _VOL_WINDOW lecturas
    min_p = max(lookback, 20)
    vol_threshold = std.rolling(_VOL_WINDOW, min_periods=min_p).quantile(vol_pct)
    vol_ok = std <= vol_threshold

    return r, mean, std, z, vol_threshold, vol_ok


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct):
    r, mean, std, z, vol_threshold, vol_ok = _compute_core(df_a, df_b, lookback, vol_pct)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["r_mean"] = mean
    out["r_std"] = std
    out["z"] = z
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct):
    r, mean, std, z, vol_threshold, vol_ok = _compute_core(df_a, df_b, lookback, vol_pct)

    idx = df_a.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for t in range(n):
        zt = z_vals[t]
        if np.isnan(zt):
            continue
        ok = bool(vol_ok_vals[t]) if not np.isnan(vol_ok_vals[t]) else False

        if position == 0:
            if zt <= -z_entry and ok:
                entries_long[t] = True
                position = 1
                entry_bar = t
            elif zt >= z_entry and ok:
                entries_short[t] = True
                position = -1
                entry_bar = t
        else:
            held = t - entry_bar
            reverted = abs(zt) <= z_exit
            timed_out = held >= hold_max
            if position == 1 and (reverted or timed_out):
                exits_long[t] = True
                position = 0
                entry_bar = -1
            elif position == -1 and (reverted or timed_out):
                exits_short[t] = True
                position = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short