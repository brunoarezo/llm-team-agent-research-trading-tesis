import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, vol_n, umbral_z, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_spread = spread.diff()
    vol_real = ret_spread.rolling(window=vol_n, min_periods=vol_n).std()
    # mediana histórica usando solo información pasada (expanding, sin mirar futuro)
    vol_mediana = vol_real.expanding(min_periods=vol_n).median()

    df = pd.DataFrame(index=spread.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["vol_real"] = vol_real
    df["vol_mediana"] = vol_mediana
    df["vol_elevada"] = vol_real > vol_mediana

    return df


def generate_signals(df_a, df_b, ventana, vol_n, umbral_z, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, vol_n, umbral_z, z_out, hold_max)
    z = ind["z"]
    vol_elevada = ind["vol_elevada"].fillna(False)

    valido = z.notna()

    spread_barato = valido & (z < -umbral_z) & vol_elevada
    spread_caro = valido & (z > umbral_z) & vol_elevada

    cruce_cero = valido & (z.abs() < z_out)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = spread_barato.values
    caro_vals = spread_caro.values
    cruce_vals = cruce_cero.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_cruce = cruce_vals[i]
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_cruce or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_cruce or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto