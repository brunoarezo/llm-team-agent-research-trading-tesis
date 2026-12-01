import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # Cruce hacia abajo del umbral negativo: entrada largo del spread
    cruce_entry_largo = valid & (z < -entry_z) & (z_prev >= -entry_z)
    # Cruce hacia arriba del umbral positivo: entrada corto del spread
    cruce_entry_corto = valid & (z > entry_z) & (z_prev <= entry_z)

    # posición en curso, simulada barra a barra (sin usar futuro)
    position = 0  # 0 = flat, 1 = largo, -1 = corto
    bars_in_pos = 0

    z_vals = z.values
    entry_flags_largo = cruce_entry_largo.values
    entry_flags_corto = cruce_entry_corto.values

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi == zi else False
        zi_valid = not pd.isna(zi)

        if position == 0:
            if entry_flags_largo[i]:
                position = 1
                bars_in_pos = 0
                out_entradas_largo[i] = True
            elif entry_flags_corto[i]:
                position = -1
                bars_in_pos = 0
                out_entradas_corto[i] = True
        else:
            bars_in_pos += 1
            salir = False
            if zi_valid and abs(zi) < exit_z:
                salir = True
            elif bars_in_pos >= max_hold:
                salir = True

            if salir:
                if position == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto