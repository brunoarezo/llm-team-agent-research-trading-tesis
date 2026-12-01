import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_media": (60, 300, "int"),
    "ventana_vol": (10, 60, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_media, ventana_vol, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana_media, min_periods=ventana_media).mean()
    std_media = spread.rolling(window=ventana_media, min_periods=ventana_media).std()

    std_vol = spread.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    z = (spread - media) / std_media

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["std_media"] = std_media
    out["std_vol"] = std_vol
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana_media, ventana_vol, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_media, ventana_vol, umbral_z_entrada, umbral_z_salida, hold_max)

    z = ind["z"]
    std_vol = ind["std_vol"]

    n = len(z)
    index = z.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    # min_vol: exigir que la volatilidad del spread (ventana corta) supere
    # su propia mediana histórica hasta el momento, para evitar operar
    # cuando el desplazamiento es demasiado pequeño frente a costes.
    # Se calcula de forma expandida (solo informacion pasada) para no
    # introducir un parametro adicional de escala fija.
    std_vol_mediana = std_vol.expanding(min_periods=ventana_vol).median()

    z_vals = z.to_numpy()
    std_vol_vals = std_vol.to_numpy()
    std_vol_med_vals = std_vol_mediana.to_numpy()

    en_largo_arr = np.zeros(n, dtype=bool)
    en_corto_arr = np.zeros(n, dtype=bool)
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = std_vol_vals[i]
        vmed = std_vol_med_vals[i]

        valido = not (math.isnan(zi) or math.isnan(vi) or math.isnan(vmed))
        vol_suficiente = valido and (vi > vmed)

        if posicion == 1:
            barras_en_posicion += 1
            salir = (not valido) or (abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = (not valido) or (abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        else:
            if valido and vol_suficiente:
                if zi < -umbral_z_entrada:
                    en_largo_arr[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z_entrada:
                    en_corto_arr[i] = True
                    posicion = -1
                    barras_en_posicion = 0

    entradas_largo = pd.Series(en_largo_arr, index=index)
    salidas_largo = pd.Series(sal_largo_arr, index=index)
    entradas_corto = pd.Series(en_corto_arr, index=index)
    salidas_corto = pd.Series(sal_corto_arr, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto