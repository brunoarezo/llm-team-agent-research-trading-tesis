import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_n": (10, 100, "int"),
    "vol_mult": (1.2, 4.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    return log_ratio, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_n, vol_mult):
    log_ratio, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)

    ret_ratio = log_ratio.diff()
    vol_real = ret_ratio.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_real.rolling(window=250, min_periods=vol_n).median()

    vol_ok = vol_real <= (vol_mult * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_n, vol_mult):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_n, vol_mult)
    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    zscore_prev = zscore.shift(1)

    cruza_abajo_entrada = (zscore_prev >= -umbral_entrada) & (zscore < -umbral_entrada)
    cruza_arriba_entrada = (zscore_prev <= umbral_entrada) & (zscore > umbral_entrada)

    entradas_largo = cruza_abajo_entrada & vol_ok
    entradas_corto = cruza_arriba_entrada & vol_ok

    dentro_banda = zscore.abs() <= umbral_salida
    fuera_banda_prev = zscore_prev.abs() > umbral_salida

    cruza_a_banda = dentro_banda & fuera_banda_prev

    salidas_largo = cruza_a_banda.copy()
    salidas_corto = cruza_a_banda.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto