import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (200, 1200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media_ratio = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_ratio = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media_ratio) / desv_ratio
    z_prev = z.shift(1)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media_ratio": media_ratio,
            "desv_ratio": desv_ratio,
            "z": z,
            "z_prev": z_prev,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].values
    z_prev_vals = ind["z_prev"].values

    posicion = 0
    barras_en_trade = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            continue

        if posicion == 0:
            entra_largo = (zi < -z_entrada) and (zpi <= zi)
            entra_corto = (zi > z_entrada) and (zpi >= zi)

            if entra_largo and not entra_corto:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_trade = 0
            elif entra_corto and not entra_largo:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_trade = 0
        else:
            barras_en_trade += 1
            sale = (abs(zi) <= z_salida) or (barras_en_trade >= hold_max)

            if sale:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto