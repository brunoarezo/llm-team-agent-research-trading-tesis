import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.75, "float"),
    "ventana_vol": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    r = r.reindex(close_a.index)

    media = r.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = r.rolling(ventana_z, min_periods=ventana_z).std()
    z = (r - media) / desv.replace(0, np.nan)

    dif_r = r.diff()
    vol_actual = dif_r.rolling(ventana_vol, min_periods=ventana_vol).std()
    vol_mediana = vol_actual.rolling(ventana_vol * 5, min_periods=ventana_vol * 5).median()

    residuo_tranquilo = vol_actual < vol_mediana

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["residuo_tranquilo"] = residuo_tranquilo
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, ventana_vol, hold_max)
    z = ind["z"]
    tranquilo = ind["residuo_tranquilo"].fillna(False)

    valido = z.notna()

    cond_largo = (z < -umbral_z) & tranquilo & valido
    cond_corto = (z > umbral_z) & tranquilo & valido
    cond_salida_z = (z.abs() < umbral_salida) & valido

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        es_largo_now = bool(cond_largo.iloc[i])
        es_corto_now = bool(cond_corto.iloc[i])
        es_salida_now = bool(cond_salida_z.iloc[i])

        if posicion == 0:
            if es_largo_now and not es_corto_now:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif es_corto_now and not es_largo_now:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if es_salida_now or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if es_salida_now or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto