import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (24, 450, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.0, "float"),
    "z_stop": (3.5, 7.0, "float"),
    "hold_max": (8, 150, "int"),
}


def _spread_z(df_a, df_b, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    mean_s = s.rolling(z_len, min_periods=z_len).mean()
    std_s = s.rolling(z_len, min_periods=z_len).std()
    z = (s - mean_s) / std_s.replace(0.0, np.nan)
    return s, mean_s, std_s, z


def indicators(df_a, df_b, z_len, z_in, z_out, z_stop, hold_max):
    s, mean_s, std_s, z = _spread_z(df_a, df_b, z_len)

    # Percentil alto de la propia dispersión (std_s), calculado solo con
    # información pasada (rolling expanding sobre la ventana de std_s).
    std_pct_rank = std_s.rolling(z_len, min_periods=z_len).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["std_pct_rank"] = std_pct_rank
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    std_pct_rank = ind["std_pct_rank"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    pct_vals = std_pct_rank.values

    # Evita entrar cuando la dispersión reciente está en régimen de ruptura
    # (percentil muy alto de volatilidad del spread): umbral fijo razonable.
    regime_ok_thresh = 0.90

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        pcti = pct_vals[i]

        if np.isnan(zi):
            # sin datos suficientes todavía
            continue

        regime_ok = (not np.isnan(pcti)) and (pcti < regime_ok_thresh)

        if position == 0:
            if zi < -z_in and regime_ok:
                entries_long[idx[i]] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and regime_ok:
                entries_short[idx[i]] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= hold_max:
                exits_long[idx[i]] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= hold_max:
                exits_short[idx[i]] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short