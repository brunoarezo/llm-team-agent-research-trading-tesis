import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desvio = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desvio
    z = z.replace([np.inf, -np.inf], np.nan)

    r_delta = r.diff()

    return idx, r, media, desvio, z, r_delta


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    idx, r, media, desvio, z, r_delta = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["r_delta"] = r_delta
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    idx, r, media, desvio, z, r_delta = _spread_zscore(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy(copy=True)
    delta_vals = r_delta.to_numpy(copy=True)

    entrada_largo_arr = np.zeros(n, dtype=bool)
    salida_largo_arr = np.zeros(n, dtype=bool)
    entrada_corto_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = delta_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            señal_largo = (zi < -umbral_z) and (not np.isnan(di)) and (di < 0)
            señal_corto = (zi > umbral_z) and (not np.isnan(di)) and (di > 0)

            if señal_largo and not señal_corto:
                entrada_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif señal_corto and not señal_largo:
                entrada_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salida_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salida_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entrada_largo_arr, index=idx)
    salidas_largo = pd.Series(salida_largo_arr, index=idx)
    entradas_corto = pd.Series(entrada_corto_arr, index=idx)
    salidas_corto = pd.Series(salida_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto