import pandas as pd
import numpy as np
import math

# A = ndx, B = sp500
# Largo del spread = comprar ndx (A) y vender sp500 (B)
# Corto del spread = vender ndx (A) y comprar sp500 (B)

PARAM_SPACE = {
    "ventana": (100, 800, "int"),   # normalizacion larga del residuo (aprox. 2-4 semanas en barras 1h)
    "p": (3, 30, "int"),            # barras para medir la pendiente de la media movil del spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada por dislocacion del z-score
    "z_out": (0.1, 1.5, "float"),   # umbral de salida por reversion hacia la media
    "z_stop": (2.5, 5.0, "float"),  # umbral de stop por dislocacion que no revierte
}


def indicators(df_a, df_b, ventana, p, z_in, z_out, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    std_seguro = std.replace(0.0, np.nan)

    z = (spread - media) / std_seguro
    pendiente = media.diff(p)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["pendiente"] = pendiente
    return out


def generate_signals(df_a, df_b, ventana, p, z_in, z_out, z_stop):
    ind = indicators(df_a, df_b, ventana, p, z_in, z_out, z_stop)
    z = ind["z"]
    pendiente = ind["pendiente"]
    z_prev = z.shift(1)

    # Se garantiza el orden logico z_out < z_in < z_stop sin anadir parametros nuevos
    z_out_eff = np.minimum(z_out, z_in * 0.999)
    z_stop_eff = np.maximum(z_stop, z_in * 1.001)

    valido = z.notna() & z_prev.notna() & pendiente.notna()

    # Entradas: dislocacion del spread mas alla de z_in pero sin llegar aun al stop,
    # y con la deriva de la media del residuo no en contra de la operacion.
    entradas_largo = valido & (z < -z_in) & (z >= -z_stop_eff) & (pendiente >= 0)
    entradas_corto = valido & (z > z_in) & (z <= z_stop_eff) & (pendiente <= 0)

    # Salidas por reversion: el z-score cruza de vuelta hacia el umbral de salida (mas cercano a la media que z_in).
    cruce_reversion_largo = (z > -z_out_eff) & (z_prev <= -z_out_eff)
    cruce_reversion_corto = (z < z_out_eff) & (z_prev >= z_out_eff)

    # Salidas por stop: la dislocacion se profundiza mas alla de z_stop, no hay reversion.
    cruce_stop_largo = (z < -z_stop_eff) & (z_prev >= -z_stop_eff)
    cruce_stop_corto = (z > z_stop_eff) & (z_prev <= z_stop_eff)

    salidas_largo = valido & (cruce_reversion_largo | cruce_stop_largo)
    salidas_corto = valido & (cruce_reversion_corto | cruce_stop_corto)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto