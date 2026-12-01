import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0001, 0.01, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s = log(usdchf) + log(eurusd): la suma cancela la pata dólar común
    # (usdchf = chf/usd, eurusd = usd/eur -> el producto/suma en log aproxima eurchf)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desviacion.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_ok"] = desviacion >= vol_min

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_min, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)
    z_valid = z.notna()

    entradas_largo = (z < -umbral_z) & vol_ok & z_valid
    entradas_corto = (z > umbral_z) & vol_ok & z_valid

    # Garantizar exclusividad mutua (por construcción no deberían solaparse,
    # pero se fuerza explícitamente por seguridad ante NaN/bordes)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    salida_por_z = z.abs() < umbral_salida
    salida_por_z = salida_por_z & z_valid

    n = len(z)
    idx = z.index
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salida_z_vals = salida_por_z.values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto