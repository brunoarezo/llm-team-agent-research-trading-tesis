import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "umbral_z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = spread.rolling(window=ventana, min_periods=ventana).std().shift(1)
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    desv_media_larga = desv.rolling(window=ventana * 4, min_periods=ventana * 4).mean().shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_media_larga"] = desv_media_larga
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, umbral_z_stop, hold_max)
    z = ind["z"]
    desv = ind["desv"]
    desv_media_larga = ind["desv_media_larga"]

    desv_min_frac = 0.5
    filtro_volatilidad = desv > (desv_min_frac * desv_media_larga)

    valido = z.notna() & desv_media_larga.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    idx = df_a.index
    z_vals = z.values
    filtro_vals = filtro_volatilidad.values
    valido_vals = valido.values

    for i in range(len(idx)):
        zi = z_vals[i]
        es_valido = valido_vals[i]
        pasa_filtro = filtro_vals[i] if not pd.isna(filtro_vals[i]) else False

        if not es_valido or pd.isna(zi):
            barras_en_posicion = barras_en_posicion + 1 if (en_largo or en_corto) else 0
            continue

        if en_largo:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max) or (abs(zi) > umbral_z_stop)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max) or (abs(zi) > umbral_z_stop)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_posicion = 0
        else:
            if pasa_filtro:
                if zi < -umbral_z_entrada:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_posicion = 0
                elif zi > umbral_z_entrada:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto