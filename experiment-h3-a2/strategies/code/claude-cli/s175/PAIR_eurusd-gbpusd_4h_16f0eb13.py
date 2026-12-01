import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (40, 160, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_barras": (2, 20, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, min_barras, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    signo = pd.Series(np.sign(zscore.fillna(0.0)), index=zscore.index)
    cambio_signo = signo.diff().fillna(0.0) != 0.0
    # barras transcurridas desde el último cruce por cero del z-score
    idx_pos = pd.Series(np.arange(len(zscore)), index=zscore.index)
    idx_ultimo_cruce = idx_pos.where(cambio_signo).ffill()
    barras_desde_cruce = (idx_pos - idx_ultimo_cruce)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["barras_desde_cruce"] = barras_desde_cruce
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, min_barras, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, min_barras, hold_max)
    zscore = ind["zscore"]
    barras_desde_cruce = ind["barras_desde_cruce"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()
    barras_cruce = barras_desde_cruce.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        bdc = barras_cruce[i]
        valido_reentrada = (not np.isnan(bdc)) and (bdc >= min_barras)

        if en_largo:
            barras_en_pos += 1
            if zi >= 0.0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if zi <= 0.0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zi < -umbral_z and valido_reentrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_z and valido_reentrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto