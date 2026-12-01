import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a / close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida)
    z = ind["z"]
    z_prev = ind["z_prev"]

    z_valid = z.notna() & z_prev.notna()

    # BARATO: z muy negativo pero ya girando (menos negativo que la barra previa)
    entradas_largo = z_valid & (z < -z_entrada) & (z > z_prev)

    # CARO: z muy positivo pero ya girando (menos positivo que la barra previa)
    entradas_corto = z_valid & (z > z_entrada) & (z < z_prev)

    # Exclusividad mutua (por construcción ya son excluyentes al requerir signos opuestos,
    # pero se fuerza explícitamente por robustez numérica)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = z_valid & (z.abs() < z_salida)
    salidas_corto = z_valid & (z.abs() < z_salida)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto