import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "max_barras": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    # Mediana de largo plazo de la desviación estándar del spread, calculada
    # de forma expansiva y usando solo información hasta la barra actual
    # (shift(1) para no incluir la barra en curso en su propia referencia).
    desv_mediana_larga = desv.expanding(min_periods=ventana).median().shift(1)

    vol_ratio = desv / desv_mediana_larga.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["desv_mediana_larga"] = desv_mediana_larga
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_max, max_barras)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vr_vals = vol_ratio.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        vr = vr_vals[i]

        if math.isnan(z):
            # Sin dato válido: no se puede evaluar la condición, no hay señal.
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        vol_ok = (not math.isnan(vr)) and (vr <= vol_max)

        if en_largo:
            barras_en_pos += 1
            salir = (z > -umbral_salida) or (barras_en_pos >= max_barras)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (z < umbral_salida) or (barras_en_pos >= max_barras)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if z <= -umbral_z and vol_ok:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif z >= umbral_z and vol_ok:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto