import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "disp_max": (1.1, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ventana_disp = ventana * 3
    desv_media_larga = desv.rolling(window=ventana_disp, min_periods=ventana_disp).mean()
    disp = desv / desv_media_larga

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp"] = disp
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_max, hold_max)
    z = ind["z"]
    disp = ind["disp"]

    valido = z.notna() & disp.notna()

    filtro_disp = disp < disp_max

    entradas_largo = (z < -umbral_z_entrada) & filtro_disp & valido
    entradas_corto = (z > umbral_z_entrada) & filtro_disp & valido

    # Aseguramos exclusividad estricta (no deberían solaparse por construcción, pero se refuerza)
    solape = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solape
    entradas_corto = entradas_corto & ~solape

    salida_por_z = (z.abs() < umbral_z_salida) & valido

    # Conteo de barras transcurridas desde una entrada potencial, para forzar salida por hold_max.
    # Se construye de forma causal: para cada posición de índice, contamos barras desde la última
    # entrada larga o corta observada hasta esa barra (sin mirar al futuro).
    n = len(z)
    entrada_larga_arr = entradas_largo.to_numpy()
    entrada_corta_arr = entradas_corto.to_numpy()
    salida_z_arr = salida_por_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entrada_larga_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entrada_corta_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto