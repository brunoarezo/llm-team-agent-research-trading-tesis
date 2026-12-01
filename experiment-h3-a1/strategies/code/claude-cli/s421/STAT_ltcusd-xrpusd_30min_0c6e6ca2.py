import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_media": (20, 280, "int"),
    "umbral_z": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.2, "float"),
    "filtro_actividad": (0.5, 2.0, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, ventana_media, umbral_z, z_salida, filtro_actividad, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(ventana_media, min_periods=ventana_media).mean()
    desv = log_ratio.rolling(ventana_media, min_periods=ventana_media).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    log_ratio_prev = log_ratio.shift(1)

    z = (log_ratio_prev - media_prev) / desv_prev.replace(0, np.nan)

    vol_media_a = vol_a.rolling(48, min_periods=48).mean()
    vol_media_b = vol_b.rolling(48, min_periods=48).mean()

    vol_a_prev = vol_a.shift(1)
    vol_b_prev = vol_b.shift(1)
    vol_media_a_prev = vol_media_a.shift(1)
    vol_media_b_prev = vol_media_b.shift(1)

    actividad_a = vol_a_prev / vol_media_a_prev.replace(0, np.nan)
    actividad_b = vol_b_prev / vol_media_b_prev.replace(0, np.nan)

    actividad_ok = (actividad_a >= filtro_actividad) & (actividad_b >= filtro_actividad)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["actividad_a"] = actividad_a
    out["actividad_b"] = actividad_b
    out["actividad_ok"] = actividad_ok
    return out


def generate_signals(df_a, df_b, ventana_media, umbral_z, z_salida, filtro_actividad, hold_max):
    ind = indicators(df_a, df_b, ventana_media, umbral_z, z_salida, filtro_actividad, hold_max)
    idx = ind.index
    z = ind["z"]
    actividad_ok = ind["actividad_ok"].fillna(False)

    valid = z.notna()

    entradas_largo_raw = valid & actividad_ok & (z < -umbral_z)
    entradas_corto_raw = valid & actividad_ok & (z > umbral_z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    el_raw = entradas_largo_raw.values
    ec_raw = entradas_corto_raw.values
    val_arr = valid.values

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = val_arr[i]

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if vi and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if vi and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if el_raw[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ec_raw[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto