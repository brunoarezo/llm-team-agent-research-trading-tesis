import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "umbral_z_entrada": (1.2, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "percentil_disp": (20, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                percentil_disp, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    residuo = log_a - log_b
    media = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv = residuo.rolling(window=ventana, min_periods=ventana).std()

    z = (residuo - media) / desv

    disp_percentil = desv.rolling(window=250, min_periods=ventana).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_percentil"] = disp_percentil
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      percentil_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      percentil_disp, hold_max)

    z = ind["z"]
    disp_ok = ind["disp_percentil"] > percentil_disp

    valido = z.notna() & disp_ok.notna()

    cond_largo = valido & (z < -umbral_z_entrada) & disp_ok
    cond_corto = valido & (z > umbral_z_entrada) & disp_ok
    cond_cierre_z = valido & (z.abs() < umbral_z_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values
    cond_cierre_vals = cond_cierre_z.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cond_cierre_vals[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_vals[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto