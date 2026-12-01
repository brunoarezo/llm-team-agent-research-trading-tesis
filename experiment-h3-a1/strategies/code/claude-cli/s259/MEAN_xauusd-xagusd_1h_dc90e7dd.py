import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "mult_movimiento": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, mult_movimiento):
    ratio = df_a["close"] / df_b["close"]

    mediana = ratio.rolling(ventana, min_periods=ventana).median().shift(1)
    desviacion = ratio.rolling(ventana, min_periods=ventana).std(ddof=0).shift(1)
    dist = (ratio - mediana) / desviacion

    move_n = max(3, int(round(ventana / 10)))
    ret_a = df_a["close"].pct_change(move_n)
    ret_b = df_b["close"].pct_change(move_n)
    ret_a_prev = ret_a.shift(1)
    ret_b_prev = ret_b.shift(1)

    plata_domina = ret_b_prev.abs() > (mult_movimiento * ret_a_prev.abs())

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mediana"] = mediana
    out["desviacion"] = desviacion
    out["dist"] = dist
    out["ret_a_prev"] = ret_a_prev
    out["ret_b_prev"] = ret_b_prev
    out["plata_domina"] = plata_domina
    out["move_n"] = move_n
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, z_stop, mult_movimiento):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, z_stop, mult_movimiento)

    dist = ind["dist"]
    plata_domina = ind["plata_domina"].fillna(False)

    valido = dist.notna()

    entradas_largo = valido & plata_domina & (dist <= -umbral_z)
    entradas_corto = valido & plata_domina & (dist >= umbral_z)

    dist_abs = dist.abs()
    salidas_por_reversion = valido & (dist_abs <= z_salida)
    salidas_por_stop = valido & (dist_abs >= z_stop)

    salidas_largo = salidas_por_reversion | salidas_por_stop
    salidas_corto = salidas_por_reversion | salidas_por_stop

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto