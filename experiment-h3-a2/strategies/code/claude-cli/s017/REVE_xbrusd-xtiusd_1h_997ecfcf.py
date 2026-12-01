import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entrada": (1.0, 3.0, "float"),
    "salida": (0.1, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, entrada, salida, vol_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    ventana_larga = ventana * 5
    desv_mediana = desv.rolling(ventana_larga).median()
    vol_ratio = desv / desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, entrada, salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada, salida, vol_max, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    regimen_ok = vol_ratio <= vol_max
    valido = z.notna() & regimen_ok

    entradas_largo = valido & (z < -entrada)
    entradas_corto = valido & (z > entrada)

    salidas_por_z = z.abs() < salida

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_por_z_arr = salidas_por_z.to_numpy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        quiere_largo = entradas_largo_arr[i]
        quiere_corto = entradas_corto_arr[i]

        if en_largo:
            barras_en_pos += 1
            if salidas_por_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salidas_por_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if quiere_largo and not quiere_corto:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif quiere_corto and not quiere_largo:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_final, index=idx)
    entradas_corto = pd.Series(entradas_corto_final, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto