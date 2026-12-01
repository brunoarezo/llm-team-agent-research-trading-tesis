import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "percentil_vol": (10.0, 90.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, percentil_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = close_a / close_b
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv

    vol_window = max(5, ventana // 4)
    ret_r = r.pct_change()
    vol_corta = ret_r.rolling(vol_window).std()

    q = float(np.clip(percentil_vol / 100.0, 0.01, 0.99))
    vol_umbral = vol_corta.rolling(ventana).quantile(q)

    filtro_compresion = (vol_corta < vol_umbral).fillna(False)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_umbral"] = vol_umbral
    out["filtro_compresion"] = filtro_compresion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, percentil_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, percentil_vol, hold_max)
    z = ind["z"]
    filtro = ind["filtro_compresion"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        fi = bool(filtro_vals[i])

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi < -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                    salidas_largo.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                    salidas_corto.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto