import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max):
    spread = _log_spread(df_a, df_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    zscore = (spread - mean) / std.replace(0, np.nan)

    # Volatilidad del residuo: desviación típica sobre z_n barras,
    # comparada con su propia mediana histórica sobre vol_n barras
    # (solo información pasada, sin center=True).
    vol_median = std.rolling(window=vol_n, min_periods=vol_n).median()
    vol_ok = std > vol_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "vol_median": vol_median,
            "vol_ok": vol_ok.astype(bool),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_max)
    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    vol_vals = vol_ok.to_numpy()

    for i in range(n):
        z = z_vals[i]
        vok = vol_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if vok and z < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vok and z > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z >= -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto