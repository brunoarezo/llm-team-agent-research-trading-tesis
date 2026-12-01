import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (300, 2500, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "vol_min": (0.4, 2.0, "float"),
    "hold_max": (20, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, vol_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - spread_mean) / spread_std
    z = z.replace([np.inf, -np.inf], np.nan)

    std_median = spread_std.rolling(ventana, min_periods=ventana).median()
    vol_ratio = spread_std / std_median
    vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "std_median": std_median,
            "vol_ratio": vol_ratio,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, vol_min, hold_max)
    idx = ind.index

    z = ind["z"]
    vol_ok = ind["vol_ratio"] > vol_min
    valid = z.notna() & ind["vol_ratio"].notna()

    raw_long = ((z < -umbral_z) & vol_ok & valid).to_numpy()
    raw_short = ((z > umbral_z) & vol_ok & valid).to_numpy()
    exit_zone = ((z.abs() < z_salida) & valid).to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_pos = 0

    for i in range(n):
        if in_long:
            bars_in_pos += 1
            if exit_zone[i] or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exit_zone[i] or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                in_short = False
                bars_in_pos = 0
        else:
            if raw_long[i]:
                entradas_largo[i] = True
                in_long = True
                bars_in_pos = 0
            elif raw_short[i]:
                entradas_corto[i] = True
                in_short = True
                bars_in_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )