import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_media": (20, 200, "int"),
    "vent_larga": (100, 500, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _calc(df_a, df_b, vent_media, vent_larga, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    media_corta = s.rolling(window=vent_media, min_periods=vent_media).mean()
    std_corta = s.rolling(window=vent_media, min_periods=vent_media).std()
    z = (s - media_corta) / std_corta

    media_larga = s.rolling(window=vent_larga, min_periods=vent_larga).mean()
    std_larga = s.rolling(window=vent_larga, min_periods=vent_larga).std()

    desviacion_larga = (s - media_larga).abs() / std_larga

    return s, media_corta, std_corta, z, media_larga, std_larga, desviacion_larga


def indicators(df_a, df_b, vent_media, vent_larga, z_entrada, z_salida, hold_max):
    s, media_corta, std_corta, z, media_larga, std_larga, desviacion_larga = _calc(
        df_a, df_b, vent_media, vent_larga, z_entrada, z_salida, hold_max
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_corta"] = media_corta
    out["std_corta"] = std_corta
    out["z"] = z
    out["media_larga"] = media_larga
    out["std_larga"] = std_larga
    out["desviacion_larga"] = desviacion_larga
    return out


def generate_signals(df_a, df_b, vent_media, vent_larga, z_entrada, z_salida, hold_max):
    s, media_corta, std_corta, z, media_larga, std_larga, desviacion_larga = _calc(
        df_a, df_b, vent_media, vent_larga, z_entrada, z_salida, hold_max
    )

    banda_max = 2.5

    valido_largo = desviacion_larga < banda_max

    entradas_largo = (z < -z_entrada) & valido_largo
    entradas_corto = (z > z_entrada) & valido_largo

    salidas_largo_z = z > -z_salida
    salidas_corto_z = z < z_salida

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo_z = salidas_largo_z.fillna(False)
    salidas_corto_z = salidas_corto_z.fillna(False)

    n = len(s)
    idx = s.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if bool(salidas_largo_z.iloc[i]) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if bool(salidas_corto_z.iloc[i]) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(entradas_largo.iloc[i]):
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(entradas_corto.iloc[i]):
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto