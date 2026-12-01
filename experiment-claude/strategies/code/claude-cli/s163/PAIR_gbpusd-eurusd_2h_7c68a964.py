import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "k_barras": (2, 20, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv

    ret_a_k = log_a - log_a.shift(k_barras)
    ret_b_k = log_b - log_b.shift(k_barras)

    asimetria_a = ret_a_k.abs() - ret_b_k.abs()

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a_k"] = ret_a_k
    out["ret_b_k"] = ret_b_k
    out["asimetria_a"] = asimetria_a

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max)
    z = ind["z"]
    asimetria_a = ind["asimetria_a"]

    valido = z.notna() & asimetria_a.notna()

    dislocacion_por_a = asimetria_a > 0

    entradas_largo = valido & (z < -umbral_z) & dislocacion_por_a
    entradas_corto = valido & (z > umbral_z) & dislocacion_por_a

    salidas_z = z.abs() < umbral_salida_z

    n = len(df_a.index)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_z.fillna(False).to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = entradas_largo & ~pd.Series(salidas_largo_arr, index=df_a.index) & ~pd.Series(salidas_corto_arr, index=df_a.index)
    entradas_corto_final = entradas_corto & ~pd.Series(salidas_largo_arr, index=df_a.index) & ~pd.Series(salidas_corto_arr, index=df_a.index)

    entradas_largo_final = entradas_largo_final & ~entradas_corto_final
    entradas_corto_final = entradas_corto_final & ~entradas_largo_final

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto