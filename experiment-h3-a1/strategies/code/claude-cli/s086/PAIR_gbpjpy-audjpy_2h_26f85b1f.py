import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_mult, hold_max):
    # df_a = gbpjpy, df_b = audjpy
    spread = np.log(df_a["close"]) - np.log(df_b["close"])

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()
    safe_std = spread_std.replace(0.0, np.nan)
    z = (spread - spread_mean) / safe_std

    # volatilidad realizada del spread (retornos) sobre la misma ventana
    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(lookback).std()
    # mediana histórica (causal, solo pasado) de esa volatilidad realizada
    vol_median = realized_vol.rolling(500, min_periods=lookback).median()
    safe_vol_median = vol_median.replace(0.0, np.nan)
    vol_ratio = realized_vol / safe_vol_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, vol_mult, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    idx = df_a.index
    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    vr_vals = vol_ratio.values

    for i in range(n):
        zi = z_vals[i]
        vri = vr_vals[i]

        if math.isnan(zi) or math.isnan(vri):
            continue

        if position == 0:
            vol_ok = vri <= vol_mult
            if zi < -entry_z and vol_ok:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z and vol_ok:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short