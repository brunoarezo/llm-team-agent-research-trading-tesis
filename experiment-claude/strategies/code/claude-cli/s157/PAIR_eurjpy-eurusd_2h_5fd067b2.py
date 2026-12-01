import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if en_posicion != 0 else 0
            continue

        if en_posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iat[i] = True
                en_posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iat[i] = True
                en_posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= max_barras

            if en_posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iat[i] = True
                en_posicion = 0
                barras_en_pos = 0
            elif en_posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iat[i] = True
                en_posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto