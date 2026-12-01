import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lb": (30, 150, "int"),
    "z_win": (250, 600, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df_a, df_b, lb, z_win, z_in, z_out, hold_max):
    lb = int(lb)
    z_win = int(z_win)

    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_acum_a = log_close_a - log_close_a.shift(lb)
    ret_acum_b = log_close_b - log_close_b.shift(lb)

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desv = spread.rolling(window=z_win, min_periods=z_win).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lb, z_win, z_in, z_out, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, lb, z_win, z_in, z_out, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if zv < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir_por_reversion = abs(zv) < z_out
            salir_por_tiempo = bars_in_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto