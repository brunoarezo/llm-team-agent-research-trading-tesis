import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "barras_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, barras_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, barras_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0
    # Bandera de "listo para entrar": solo se permite una nueva entrada
    # una vez que z ha vuelto a estar dentro de la banda de entrada tras
    # haber estado fuera (evita reentradas continuas mientras |z| sigue
    # fuera del umbral sin haber cruzado desde dentro).
    armado_largo = True
    armado_corto = True

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        # Actualizar armado: si z vuelve a estar dentro del umbral de entrada,
        # se rearma la posibilidad de una nueva entrada en ese lado.
        if zi > -umbral_entrada_z:
            armado_largo = True
        if zi < umbral_entrada_z:
            armado_corto = True

        if estado == 0:
            if zi < -umbral_entrada_z and armado_largo:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_posicion = 0
                armado_largo = False
            elif zi > umbral_entrada_z and armado_corto:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_posicion = 0
                armado_corto = False
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida_z or barras_en_posicion >= barras_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida_z or barras_en_posicion >= barras_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto