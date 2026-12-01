import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 300, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(z_window).mean().shift(1)
    desv = spread.rolling(z_window).std().shift(1)

    valid_count = spread.rolling(z_window).count().shift(1)
    valido = (desv > 0) & (valid_count >= z_window)

    z = (spread - media) / desv
    z = z.where(valido)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["valido"] = valido
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max)
    z = ind["z"]
    valido = ind["valido"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion != 0:
            barras_en_pos += 1
            salir_por_z = vi and not math.isnan(zi) and abs(zi) <= z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_z or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if vi and not math.isnan(zi):
            if zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto