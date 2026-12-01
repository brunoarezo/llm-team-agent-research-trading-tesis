import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_vol": (0.0002, 0.01, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=lookback, min_periods=lookback).mean()
    sigma = r.rolling(window=lookback, min_periods=lookback).std()

    z = (r - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_ok"] = sigma > min_vol

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi) or not vi:
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto