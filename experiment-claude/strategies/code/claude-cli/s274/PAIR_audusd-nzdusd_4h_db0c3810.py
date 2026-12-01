import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "barras_impulso": (2, 20, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
}


def indicators(df_a, df_b, ventana_larga, barras_impulso, z_entrada, z_salida):
    log_ratio = np.log(df_a["close"] / df_b["close"])

    media = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    impulso = log_ratio - log_ratio.shift(barras_impulso)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["impulso"] = impulso

    return out


def generate_signals(df_a, df_b, ventana_larga, barras_impulso, z_entrada, z_salida):
    ind = indicators(df_a, df_b, ventana_larga, barras_impulso, z_entrada, z_salida)

    zscore = ind["zscore"]
    impulso = ind["impulso"]

    valido = zscore.notna() & impulso.notna()

    condicion_barata = (zscore < -z_entrada) & (impulso < 0) & valido
    condicion_cara = (zscore > z_entrada) & (impulso > 0) & valido

    entradas_largo = condicion_barata & ~condicion_cara
    entradas_corto = condicion_cara & ~condicion_barata

    cruce_salida = (zscore.abs() <= z_salida) & valido

    salidas_largo = cruce_salida.copy()
    salidas_corto = cruce_salida.copy()

    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto