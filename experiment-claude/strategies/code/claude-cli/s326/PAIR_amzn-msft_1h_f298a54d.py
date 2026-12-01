import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vel_barras": (2, 12, "int"),
    "vel_umbral": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, vel_barras, vel_umbral):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    cambio = spread - spread.shift(vel_barras)
    umbral_velocidad = vel_umbral * desviacion

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["cambio"] = cambio
    out["umbral_velocidad"] = umbral_velocidad

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, vel_barras, vel_umbral):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, vel_barras, vel_umbral)

    z = ind["z"]
    cambio = ind["cambio"]
    umbral_velocidad = ind["umbral_velocidad"]

    valido = z.notna() & cambio.notna() & umbral_velocidad.notna()

    dislocacion_rapida_abajo = cambio < -umbral_velocidad
    dislocacion_rapida_arriba = cambio > umbral_velocidad

    entradas_largo = valido & (z < -z_entrada) & dislocacion_rapida_abajo
    entradas_corto = valido & (z > z_entrada) & dislocacion_rapida_arriba

    # Exclusividad mutua en entradas (por si ambos umbrales se cumplieran en un caso degenerado)
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = valido & (z.abs() < z_salida)
    salidas_corto = valido & (z.abs() < z_salida)

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto