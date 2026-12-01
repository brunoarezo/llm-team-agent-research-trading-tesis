import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta": (0.5, 2.0, "float"),
    "vent_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_z(df_a, df_b, beta, vent_z):
    # df_a = ndx, df_b = sp500
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - beta * log_b

    media = spread.rolling(window=vent_z, min_periods=vent_z).mean()
    desv = spread.rolling(window=vent_z, min_periods=vent_z).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z, idx


def indicators(df_a, df_b, beta, vent_z, z_entrada, z_salida, hold_max):
    spread, media, desv, z, idx = _compute_z(df_a, df_b, beta, vent_z)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, beta, vent_z, z_entrada, z_salida, hold_max):
    spread, media, desv, z, idx = _compute_z(df_a, df_b, beta, vent_z)

    z_prev = z.shift(1)

    entradas_largo = (z_prev >= -z_entrada) & (z < -z_entrada)
    entradas_corto = (z_prev <= z_entrada) & (z > z_entrada)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    abs_z = z.abs()
    abs_z_prev = z_prev.abs()
    cruce_salida = (abs_z_prev >= z_salida) & (abs_z < z_salida)
    cruce_salida = cruce_salida.fillna(False)

    n = len(idx)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    cruce_salida_arr = cruce_salida.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    # Garantizar exclusividad estricta: si por algún motivo coinciden
    # entrada largo y entrada corto en la misma barra, se anulan ambas.
    conflicto = entradas_largo & entradas_corto
    if conflicto.any():
        entradas_largo = entradas_largo & ~conflicto
        entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto