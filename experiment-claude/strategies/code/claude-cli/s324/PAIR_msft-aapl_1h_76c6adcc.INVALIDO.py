import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    sma_s = s.rolling(lookback).mean()
    d = s - sma_s

    ds = s.diff()
    sigma = ds.rolling(lookback).std()

    denom = sigma * np.sqrt(lookback)
    z = d / denom.replace(0.0, np.nan)

    # marcador de primera barra de la sesión regular (cambio de día calendario)
    dates = pd.Series(s.index.date, index=s.index)
    is_first_bar = dates.ne(dates.shift(1))
    is_first_bar.iloc[0] = True

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["sma_s"] = sma_s
    out["d"] = d
    out["sigma_diff"] = sigma
    out["z"] = z
    out["is_first_bar"] = is_first_bar

    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max)
    z = ind["z"]
    is_first_bar = ind["is_first_bar"]

    valid = z.notna()

    raw_long_entry = valid & (~is_first_bar) & (z < -z_entrada)
    raw_short_entry = valid & (~is_first_bar) & (z > z_entrada)
    raw_exit = valid & (z.abs() < z_salida)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    rl = raw_long_entry.values
    rs = raw_short_entry.values
    re = raw_exit.values

    for i in range(n):
        if position == 0:
            if rl[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif rs[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if re[i] or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if re[i] or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto