import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "max_barras": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    desv_percentil = desv.rolling(window=500, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["desv_percentil"] = desv_percentil
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras)
    zscore = ind["zscore"]
    desv_percentil = ind["desv_percentil"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    regimen_ok = desv_percentil < 0.9

    z = zscore.values
    reg = regimen_ok.values
    val_ok = (~np.isnan(z)) & reg

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not np.isnan(z[i]):
            zi = z[i]
        else:
            zi = None

        if pos == 0:
            if val_ok[i] and zi is not None:
                if zi < -umbral_z_entrada:
                    ent_l[i] = True
                    pos = 1
                    barras_en_pos = 0
                elif zi > umbral_z_entrada:
                    ent_c[i] = True
                    pos = -1
                    barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if zi is not None and zi > -umbral_z_salida:
                sal_l[i] = True
                pos = 0
                barras_en_pos = 0
            elif barras_en_pos >= max_barras:
                sal_l[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if zi is not None and zi < umbral_z_salida:
                sal_c[i] = True
                pos = 0
                barras_en_pos = 0
            elif barras_en_pos >= max_barras:
                sal_c[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto