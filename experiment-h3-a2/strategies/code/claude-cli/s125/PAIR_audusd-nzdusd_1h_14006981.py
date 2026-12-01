import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
    "hora_inicio_asia": (0, 23, "int"),
    "duracion_asia": (4, 14, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_inicio_asia, duracion_asia):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Cociente log del par (spread) usando solo cierres de barras completadas
    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / sigma

    hora = pd.Series(idx.hour, index=idx)
    fin_hora = hora_inicio_asia + duracion_asia
    if fin_hora <= 24:
        sesion_asia = (hora >= hora_inicio_asia) & (hora < fin_hora)
    else:
        fin_mod = fin_hora - 24
        sesion_asia = (hora >= hora_inicio_asia) | (hora < fin_mod)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
            "sesion_asia": sesion_asia.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, hora_inicio_asia, duracion_asia):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_inicio_asia, duracion_asia)
    idx = ind.index
    n = len(idx)

    z_vals = ind["zscore"].to_numpy(copy=True)
    sesion_vals = ind["sesion_asia"].to_numpy(copy=True)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        en_sesion = bool(sesion_vals[i])

        if not np.isfinite(z):
            continue

        salio_este_bar = False

        if posicion == 1:
            barras_en_posicion += 1
            if z >= 0.0 or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_este_bar = True
        elif posicion == -1:
            barras_en_posicion += 1
            if z <= 0.0 or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_este_bar = True

        if posicion == 0 and not salio_este_bar:
            if en_sesion and z < -umbral_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif en_sesion and z > umbral_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto