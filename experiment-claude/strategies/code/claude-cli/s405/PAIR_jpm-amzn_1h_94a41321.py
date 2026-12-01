import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (5, 80, "int"),
    "z_len": (50, 400, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 80, "int"),
}


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, lookback_bars, z_len, z_entrada, z_salida, hold_max):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = close_a.pct_change(lookback_bars)
    ret_b = close_b.pct_change(lookback_bars)

    spread = ret_a - ret_b
    spread_mean = spread.rolling(z_len).mean()
    spread_std = spread.rolling(z_len).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback_bars, z_len, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, z_len, z_entrada, z_salida, hold_max)
    idx = ind.index
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    n = len(z_vals)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto