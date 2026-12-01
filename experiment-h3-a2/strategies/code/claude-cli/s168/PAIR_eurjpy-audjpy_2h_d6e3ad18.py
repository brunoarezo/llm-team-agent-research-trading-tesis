import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - mean) / std

    spread_ret = spread.diff()
    roll_vol = spread_ret.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    vol_median = roll_vol.expanding(min_periods=ventana).median()
    vol_regime = roll_vol > vol_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": mean,
            "spread_std": std,
            "z": z,
            "roll_vol": roll_vol,
            "vol_median": vol_median,
            "vol_regime": vol_regime,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)

    idx = ind.index
    z = ind["z"].to_numpy()
    vol_regime = ind["vol_regime"].fillna(False).to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        voli = vol_regime[i]

        if position == 0:
            if voli and zi <= -z_entry:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif voli and zi >= z_entry:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if (zi >= -z_exit) or (abs(zi) >= z_stop) or (bars_in_pos >= hold_max):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if (zi <= z_exit) or (abs(zi) >= z_stop) or (bars_in_pos >= hold_max):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )