import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "b": (2, 24, "int"),
    "umbral_mov": (0.3, 2.0, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, b, umbral_mov):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-cociente entre las dos patas, alineado por índice común
    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / desv

    # Movimiento reciente del spread (últimas b barras cerradas) para
    # distinguir dislocación abrupta (cascada de liquidación) de deriva lenta
    r_prev_b = r.shift(b)
    mov_reciente = (r - r_prev_b).abs()
    mov_umbral = umbral_mov * desv
    dislocado = mov_reciente > mov_umbral

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mov_reciente"] = mov_reciente
    out["mov_umbral"] = mov_umbral
    out["dislocado"] = dislocado
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, b, umbral_mov):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, b, umbral_mov)
    z = ind["z"]
    dislocado = ind["dislocado"].fillna(False)

    valid = z.notna()

    # Entrada largo spread: cociente demasiado barato, y la desviación
    # provino de un movimiento brusco reciente (cascada, no deriva)
    entradas_largo = valid & dislocado & (z < -z_in)

    # Entrada corto spread: cociente demasiado caro por movimiento brusco
    entradas_corto = valid & dislocado & (z > z_in)

    # z_in > 0 garantiza que ambas condiciones son mutuamente excluyentes
    entradas_largo = entradas_largo & ~entradas_corto

    # Salidas por reversión a la media: el z-score cruza de vuelta la
    # banda interior definida por z_out
    salidas_largo = valid & (z > -z_out)
    salidas_corto = valid & (z < z_out)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto