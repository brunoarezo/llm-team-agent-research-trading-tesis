import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _zscore(df_a, df_b, ventana):
    r_a = np.log(df_a["close"])
    r_b = np.log(df_b["close"])
    s = r_a + r_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    s, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_close_a"] = np.log(df_a["close"])
    out["log_close_b"] = np.log(df_b["close"])
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    z_prev = z.shift(1)

    cruza_abajo = (z_prev >= -umbral_z_entrada) & (z < -umbral_z_entrada)
    cruza_arriba = (z_prev <= umbral_z_entrada) & (z > umbral_z_entrada)

    entradas_largo = cruza_abajo.fillna(False)
    entradas_corto = cruza_arriba.fillna(False)

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    barras_en_largo = 0
    en_corto = False
    barras_en_corto = 0

    entradas_largo_list = entradas_largo.tolist()
    entradas_corto_list = entradas_corto.tolist()
    z_list = z.tolist()

    salidas_largo_vals = [False] * n
    salidas_corto_vals = [False] * n

    for i in range(n):
        zi = z_list[i]
        valido = not (zi != zi)  # not NaN

        if en_largo:
            barras_en_largo += 1
            salir = (valido and abs(zi) < umbral_z_salida) or (barras_en_largo >= hold_max)
            if salir:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            salir = (valido and abs(zi) < umbral_z_salida) or (barras_en_corto >= hold_max)
            if salir:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_list[i]:
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto_list[i]:
                en_corto = True
                barras_en_corto = 0
        else:
            entradas_largo_list[i] = False
            entradas_corto_list[i] = False

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)
    entradas_largo = pd.Series(entradas_largo_list, index=idx)
    entradas_corto = pd.Series(entradas_corto_list, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto