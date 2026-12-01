import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "vol_q": (0.3, 0.8, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, anchor_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(anchor_n, min_periods=anchor_n).mean()
    std = spread.rolling(anchor_n, min_periods=anchor_n).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, anchor_n, z_in, z_out, vol_q, hold_max):
    spread, mean, std, z = _spread_stats(df_a, df_b, anchor_n)

    # Percentil móvil de la desviación (std) sobre la misma ventana ancla,
    # usando solo datos hasta la barra actual (sin mirar al futuro).
    vol_percentile = std.rolling(anchor_n, min_periods=anchor_n).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df_a, df_b, anchor_n, z_in, z_out, vol_q, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_in, z_out, vol_q, hold_max)
    z = ind["z"]
    vol_percentile = ind["vol_percentile"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    low_vol = vol_percentile < vol_q

    z_vals = z.values
    low_vol_vals = low_vol.values
    valid = ~np.isnan(z_vals)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        lv = low_vol_vals[i]

        if position == 0:
            if zi < -z_in and lv:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and lv:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short