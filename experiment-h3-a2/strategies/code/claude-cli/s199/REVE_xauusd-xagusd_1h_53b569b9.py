import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (6, 36, "int"),
}


def _en_solape_londres_ny(index):
    horas = index.hour
    return (horas >= 12) & (horas < 16)


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desv.replace(0.0, np.nan)
    en_solape = pd.Series(_en_solape_londres_ny(ratio.index), index=ratio.index)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_solape"] = en_solape
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    en_solape = ind["en_solape"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    solape_vals = en_solape.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        solape_i = bool(solape_vals[i]) if not pd.isna(solape_vals[i]) else False
        valido = not pd.isna(zi)

        if posicion == 0:
            if valido and solape_i:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = False
            if valido and abs(zi) < z_salida:
                debe_salir = True
            if barras_en_pos >= hold_max:
                debe_salir = True

            if debe_salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto