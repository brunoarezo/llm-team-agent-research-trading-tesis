import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (12, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    desv = ind["desv"]

    valid = desv.notna() & (desv > 0) & z.notna()

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valid_vals = valid.values

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_abiertas = 0

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                # sin dato valido, forzamos cierre por seguridad
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_abiertas = 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_abiertas = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_abiertas = 0
        else:
            barras_abiertas += 1
            if posicion == 1:
                if abs(zi) < exit_z or barras_abiertas >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_abiertas = 0
            elif posicion == -1:
                if abs(zi) < exit_z or barras_abiertas >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_abiertas = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto