import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 120, "int"),
    "umbral_entrada_z": (1.5, 2.5, "float"),
    "umbral_salida_z": (0.2, 1.0, "float"),
    "min_disp": (0.001, 0.03, "float"),
    "hold_max": (20, 80, "int"),
}


def _spread_zscore(df_a, df_b, ventana, min_disp):
    a = df_a["close"]
    b = df_b["close"]
    idx = a.index.intersection(b.index)
    a = a.loc[idx]
    b = b.loc[idx]

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)
    disp_ok = desv > min_disp

    return spread, media, desv, z, disp_ok, idx


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, min_disp, hold_max):
    spread, media, desv, z, disp_ok, idx = _spread_zscore(df_a, df_b, ventana, min_disp)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["disp_ok"] = disp_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, min_disp, hold_max):
    spread, media, desv, z, disp_ok, idx = _spread_zscore(df_a, df_b, ventana, min_disp)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = disp_ok.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        disp = disp_vals[i]

        if np.isnan(zv) or not disp:
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo_arr[i] = True
                    else:
                        salidas_corto_arr[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zv < -umbral_entrada_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > umbral_entrada_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zv) <= umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zv) <= umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto