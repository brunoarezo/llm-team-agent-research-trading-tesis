import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "trend_n": (10, 80, "int"),
    "trend_max": (0.05, 1.0, "float"),
}


def _log_ratio_and_zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desviacion.replace(0.0, np.nan)
    return log_ratio, media, desviacion, zscore


def _slope(log_ratio, trend_n):
    x = pd.Series(np.arange(trend_n, dtype=float), index=None)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    def slope_fn(y):
        y_arr = np.asarray(y, dtype=float)
        y_mean = y_arr.mean()
        cov = ((x.values - x_mean) * (y_arr - y_mean)).sum()
        return cov / x_var if x_var != 0 else np.nan

    slope = log_ratio.rolling(window=trend_n, min_periods=trend_n).apply(slope_fn, raw=True)
    return slope


def indicators(df_a, df_b, ventana, umbral_z, z_salida, trend_n, trend_max):
    log_ratio, media, desviacion, zscore = _log_ratio_and_zscore(df_a, df_b, ventana)
    pendiente = _slope(log_ratio, trend_n)
    pendiente_norm = pendiente.abs() / desviacion.replace(0.0, np.nan)
    sin_tendencia = pendiente_norm < trend_max

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["pendiente"] = pendiente
    out["pendiente_norm"] = pendiente_norm
    out["sin_tendencia"] = sin_tendencia
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, trend_n, trend_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, trend_n, trend_max)
    zscore = ind["zscore"]
    sin_tendencia = ind["sin_tendencia"].fillna(False)

    valido = zscore.notna()

    entradas_largo = valido & sin_tendencia & (zscore < -umbral_z)
    entradas_corto = valido & sin_tendencia & (zscore > umbral_z)

    zscore_prev = zscore.shift(1)

    salidas_largo = valido & (zscore_prev < -z_salida) & (zscore >= -z_salida)
    salidas_corto = valido & (zscore_prev > z_salida) & (zscore <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto