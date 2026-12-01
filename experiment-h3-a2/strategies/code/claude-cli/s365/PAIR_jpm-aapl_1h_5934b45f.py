import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_disp": (40, 400, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    comunes = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[comunes].sort_index()
    close_b = close_b.loc[comunes].sort_index()

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana).mean().shift(1)
    desviacion = log_ratio.rolling(ventana).std().shift(1)

    z = (log_ratio - media) / desviacion

    mediana_disp = desviacion.rolling(ventana_disp).median().shift(1)
    disp_activa = desviacion > mediana_disp

    out = pd.DataFrame(index=comunes)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_disp"] = mediana_disp
    out["disp_activa"] = disp_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_disp, hold_max)
    z = ind["z"]
    disp_activa = ind["disp_activa"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & disp_activa.notna()

    z_vals = z.values
    valido_vals = valido.values
    disp_vals = disp_activa.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if disp_vals[i] and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif disp_vals[i] and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto