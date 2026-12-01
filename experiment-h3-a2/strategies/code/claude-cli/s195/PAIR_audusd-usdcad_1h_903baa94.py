import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_audusd"] = log_a
    out["log_usdcad"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # cruce hacia abajo del umbral negativo -> entrada largo del spread
    cross_down = (z < -entry_z) & (z_prev >= -entry_z)
    # cruce hacia arriba del umbral positivo -> entrada corto del spread
    cross_up = (z > entry_z) & (z_prev <= entry_z)

    valid = z.notna() & z_prev.notna()
    cross_down = cross_down & valid
    cross_up = cross_up & valid

    # simulación secuencial de estado para respetar exclusividad y hold_max
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.values

    for i in range(n):
        zi = z_values[i]

        if position == 0:
            if not np.isnan(zi):
                if cross_down.iloc[i]:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif cross_up.iloc[i]:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) <= exit_z:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto