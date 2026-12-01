import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "mult_rango": (1.0, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, mult_rango, hold_max):
    # df_a = gbpusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    rango_a = df_a["high"] - df_a["low"]
    rango_medio_a = rango_a.rolling(ventana).mean()
    ratio_rango_a = rango_a / rango_medio_a

    dislocacion = ratio_rango_a > mult_rango

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rango_a"] = rango_a
    out["rango_medio_a"] = rango_medio_a
    out["ratio_rango_a"] = ratio_rango_a
    out["dislocacion"] = dislocacion
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, mult_rango, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, mult_rango, hold_max)
    z = ind["z"]
    dislocacion = ind["dislocacion"]

    barato = (z < -z_entrada) & dislocacion
    caro = (z > z_entrada) & dislocacion

    cerca_cero = z.abs() < z_salida

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & dislocacion.notna()

    posicion = 0  # 0 = plana, 1 = larga, -1 = corta
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    cerca_vals = cerca_cero.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = cerca_vals[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto