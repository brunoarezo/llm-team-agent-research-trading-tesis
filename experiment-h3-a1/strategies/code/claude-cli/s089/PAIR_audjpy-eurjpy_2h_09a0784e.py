import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_min": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_min):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    ventana_larga = ventana * 5
    mediana_desv = desv.rolling(ventana_larga, min_periods=ventana_larga).median()
    vol_activa = desv > (vol_min * mediana_desv)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["mediana_desv"] = mediana_desv
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_min)
    z = ind["zscore"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    vol_vals = vol_activa.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            if en_largo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            if en_corto:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if vi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif vi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto