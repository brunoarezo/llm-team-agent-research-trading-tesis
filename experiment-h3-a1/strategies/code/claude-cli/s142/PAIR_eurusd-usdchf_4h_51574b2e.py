import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (10, 50, "int"),
    "calm_pct": (0.5, 0.9, "float"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, calm_pct):
    # df_a = eurusd, df_b = usdchf. usdchf va invertido respecto a eurusd
    # (USD en lados opuestos), por lo que el eurchf sintético se obtiene
    # SUMANDO los logaritmos de cierre en lugar de restarlos.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b

    mean_s = s.rolling(lookback, min_periods=lookback).mean()
    std_s = s.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (s - mean_s) / std_s

    # Filtro de calma: volatilidad reciente del spread frente a su propia
    # distribución histórica (todo causal, solo con datos pasados/actuales).
    vol_win = max(5, lookback // 4)
    ret_s = s.diff()
    vol_recent = ret_s.rolling(vol_win, min_periods=vol_win).std(ddof=0)
    vol_threshold = vol_recent.rolling(lookback, min_periods=lookback).quantile(calm_pct)
    calm = vol_recent <= vol_threshold

    out = pd.DataFrame(
        {
            "spread": s,
            "mean_spread": mean_s,
            "std_spread": std_s,
            "zscore": z,
            "vol_recent": vol_recent,
            "vol_threshold": vol_threshold,
            "calm": calm,
        }
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, calm_pct):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, calm_pct)
    idx = ind.index
    z_vals = ind["zscore"].to_numpy()
    calm_vals = ind["calm"].to_numpy()
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        ci = bool(calm_vals[i])

        if position != 0:
            bars_held += 1

        if math.isnan(zi):
            if position != 0 and bars_held >= hold_max:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_held = 0
            continue

        if position == 0:
            if ci and zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif ci and zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            if abs(zi) <= z_exit or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            if abs(zi) <= z_exit or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short