import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_n": (20, 120, "int"),
    "z_n": (20, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "rango_max": (1.3, 3.0, "float"),
}


def _rolling_beta(log_a, log_b, ventana):
    mean_a = log_a.rolling(ventana).mean()
    mean_b = log_b.rolling(ventana).mean()
    cov = (log_a * log_b).rolling(ventana).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(ventana).mean() - mean_b * mean_b
    beta = cov / var_b.replace(0.0, np.nan)
    return beta


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(periodo).mean()
    return atr / close


def indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, rango_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, beta_n)
    residuo = log_a - beta * log_b

    media = residuo.rolling(z_n).mean()
    desv = residuo.rolling(z_n).std()
    z = (residuo - media) / desv.replace(0.0, np.nan)

    atr_rel_a = _atr(df_a, 14)
    atr_rel_b = _atr(df_b, 14)
    cociente_atr = atr_rel_a / atr_rel_b.replace(0.0, np.nan)

    filtro_ok = (cociente_atr >= (1.0 / rango_max)) & (cociente_atr <= rango_max)

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["residuo"] = residuo
    out["media_residuo"] = media
    out["desv_residuo"] = desv
    out["z"] = z
    out["atr_rel_a"] = atr_rel_a
    out["atr_rel_b"] = atr_rel_b
    out["cociente_atr"] = cociente_atr
    out["filtro_ok"] = filtro_ok
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entrada, z_salida, rango_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, rango_max)
    z = ind["z"]
    filtro_ok = ind["filtro_ok"].fillna(False)

    valido = z.notna() & filtro_ok

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salidas_largo = z.notna() & (z.abs() < z_salida)
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto