import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_media, umbral_z, umbral_salida, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana_media, min_periods=ventana_media).mean()
    desv = ratio.rolling(window=ventana_media, min_periods=ventana_media).std()
    z = (ratio - media) / desv

    ventana_mediana = ventana_media * 3
    desv_mediana = desv.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    desv_expandida = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_expandida"] = desv_expandida
    return out


def generate_signals(df_a, df_b, ventana_media, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_media, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    desv_expandida = ind["desv_expandida"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_ok = desv_expandida.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        ok = desv_ok[i]
        valido = not np.isnan(zv)

        if posicion == 0:
            if valido and ok and zv < -umbral_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and ok and zv > umbral_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (valido and abs(zv) < umbral_salida) or (barras_en_pos >= hold_max):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valido and abs(zv) < umbral_salida) or (barras_en_pos >= hold_max):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto