import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (100, 700, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "vol_n": (10, 100, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    zscore = (spread - mean) / std

    vol = spread.rolling(window=vol_n, min_periods=vol_n).std()
    vol_median = vol.rolling(window=z_n, min_periods=z_n).median()
    compressed = (vol < vol_median).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "vol": vol,
            "vol_median": vol_median,
            "compressed": compressed,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, vol_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_n, hold_max)
    z = ind["zscore"]
    compressed = ind["compressed"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    comp_vals = compressed.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ci = comp_vals[i]

        if math.isnan(zi) or math.isnan(ci):
            continue

        if position == 0:
            if ci >= 1.0 and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ci >= 1.0 and zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto