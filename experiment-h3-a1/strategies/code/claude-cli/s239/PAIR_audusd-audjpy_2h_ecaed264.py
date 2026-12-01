import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga": (100, 600, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_std_mult": (0.3, 1.2, "float"),
}


def _spread(df_a, df_b):
    # s = log(audjpy) - log(audusd) ~ proporcional a log(usdjpy)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_b - log_a
    return s


def indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_std_mult):
    s = _spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    std = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / std

    std_mediana_larga = std.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    std_ok = std > (min_std_mult * std_mediana_larga)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_mediana_larga"] = std_mediana_larga
    out["std_ok"] = std_ok
    return out


def generate_signals(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_std_mult):
    ind = indicators(df_a, df_b, ventana, ventana_larga, umbral_z_entrada, umbral_z_salida, min_std_mult)

    z = ind["z"]
    std_ok = ind["std_ok"]

    valid = z.notna() & std_ok

    entradas_largo = valid & (z < -umbral_z_entrada)
    entradas_corto = valid & (z > umbral_z_entrada)

    # Salidas por convergencia (no dependen del filtro de std, solo de z valido)
    z_valido = z.notna()
    salidas_largo = z_valido & (z.abs() < umbral_z_salida)
    salidas_corto = z_valido & (z.abs() < umbral_z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad entre entrada largo y entrada corto (no pueden coincidir por construccion,
    # pero se fuerza por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto