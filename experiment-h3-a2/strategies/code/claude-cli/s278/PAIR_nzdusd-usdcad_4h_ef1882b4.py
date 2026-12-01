import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "umbral_deriva": (0.05, 0.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, umbral_deriva, hold_max):
    spread = np.log(df_a["close"]) + np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    n_deriva = max(int(ventana // 4), 1)
    pendiente = media.diff(n_deriva) / n_deriva
    pendiente_norm = pendiente.abs() / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente_norm"] = pendiente_norm
    out["deriva_ok"] = pendiente_norm < umbral_deriva
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, umbral_deriva, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, umbral_deriva, hold_max)
    z = ind["z"]
    deriva_ok = ind["deriva_ok"].fillna(False)

    valido = z.notna()

    entradas_largo = valido & deriva_ok & (z < -umbral_z)
    entradas_corto = valido & deriva_ok & (z > umbral_z)

    salidas_por_z = valido & (z.abs() < z_salida)

    n = len(z)
    idx = z.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_por_z.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)
    salidas_largo_final = pd.Series(salidas_largo, index=idx)
    salidas_corto_final = pd.Series(salidas_corto, index=idx)

    posicion = 0
    barras_en_pos = 0
    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                entradas_largo_final.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final