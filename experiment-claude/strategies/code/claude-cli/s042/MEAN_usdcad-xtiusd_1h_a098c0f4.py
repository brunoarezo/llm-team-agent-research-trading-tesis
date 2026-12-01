import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (5, 60, "int"),
    "beta": (0.1, 2.0, "float"),
    "ventana_larga": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, beta, ventana_larga, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retornos acumulados de N barras (usa solo el pasado: close_t / close_{t-N} - 1)
    ret_a = close_a.pct_change(ventana)
    ret_b = close_b.pct_change(ventana)

    # Residuo: usdcad sube cuando el crudo baja, de ahi que con beta > 0
    # z_raw ~ 0 cuando ambos movimientos estan alineados con esa relacion inversa.
    z_raw = ret_a + beta * ret_b

    # Desviacion movil (trailing) del residuo
    z_std = z_raw.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z_score = z_raw / z_std.replace(0.0, np.nan)
    banda_inferior = -umbral_z * z_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_usdcad"] = ret_a
    out["ret_xtiusd"] = ret_b
    out["z_raw"] = z_raw
    out["z_std"] = z_std
    out["z_score"] = z_score
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df_a, df_b, ventana, beta, ventana_larga, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, beta, ventana_larga, umbral_z, hold_max)
    z_raw = ind["z_raw"]
    banda_inferior = ind["banda_inferior"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    condicion_entrada = (z_raw < banda_inferior) & z_raw.notna() & banda_inferior.notna()

    z_values = z_raw.to_numpy()
    cond_values = condicion_entrada.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    z_prev = np.nan

    for i in range(n):
        z_actual = z_values[i]

        if en_posicion:
            barras_en_posicion += 1
            cruce_cero = (
                not np.isnan(z_prev)
                and not np.isnan(z_actual)
                and z_prev < 0.0
                and z_actual >= 0.0
            )
            agotado = barras_en_posicion >= hold_max
            if cruce_cero or agotado:
                salidas_largo.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_values[i]:
                entradas_largo.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

        if not np.isnan(z_actual):
            z_prev = z_actual

    # La idea original opera solo el lado largo del spread (usdcad barato
    # respecto de lo que el crudo justifica); no se define pata corta.
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto