import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ret": (3, 30, "int"),
    "ventana_z": (20, 200, "int"),
    "banda": (1.0, 3.5, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana_ret, ventana_z, banda, salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(ventana_ret)
    r_b = log_b - log_b.shift(ventana_ret)

    d = r_b - r_a

    denom = d.pow(2).rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = np.sqrt(denom)

    z = d / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_z, banda, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana_ret, ventana_z, banda, salida_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    z_prev_vals = z_prev.values

    valid = ~np.isnan(z_vals) & ~np.isnan(z_prev_vals)

    # Spread BARATO -> largo el spread (comprar B/plata, vender A/oro)
    cond_largo = valid & (z_vals <= -banda) & (z_prev_vals > -banda)
    # Spread CARO -> corto el spread (comprar A/oro, vender B/plata)
    cond_corto = valid & (z_vals >= banda) & (z_prev_vals < banda)

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_es_valido = not np.isnan(zi)

        if posicion == 0:
            if cond_largo[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if z_es_valido and (zi >= 0.0 or abs(zi) <= salida_z):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if z_es_valido and (zi <= 0.0 or abs(zi) <= salida_z):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto