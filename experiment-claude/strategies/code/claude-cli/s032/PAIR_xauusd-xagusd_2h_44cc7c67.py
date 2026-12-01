import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),        # ventana para media/desv. del log-ratio
    "z_entrada": (1.0, 3.0, "float"),   # umbral de desacople para entrar
    "z_stop": (2.5, 6.0, "float"),      # umbral de stop si el desacople sigue ampliando
    "d": (1, 20, "int"),                # nº de barras recientes en que debió cruzarse z_entrada
    "max_barras": (5, 60, "int"),       # nº máximo de barras en posición
}


def indicators(df_a, df_b, ventana, z_entrada, z_stop, d, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    sigma = r.rolling(ventana, min_periods=ventana).std()
    sigma_segura = sigma.replace(0.0, np.nan)
    z = (r - media) / sigma_segura

    z_prev = z.shift(1)

    # Momento exacto en que z cruza hacia fuera de la banda (desacople fresco)
    cruce_bajo = (z < -z_entrada) & (z_prev >= -z_entrada)
    cruce_alto = (z > z_entrada) & (z_prev <= z_entrada)

    # ¿Hubo un cruce de ese tipo en las últimas d barras (incluida la actual)?
    cruce_reciente_bajo = cruce_bajo.rolling(d, min_periods=1).max().fillna(0).astype(bool)
    cruce_reciente_alto = cruce_alto.rolling(d, min_periods=1).max().fillna(0).astype(bool)

    return pd.DataFrame(
        {
            "log_ratio": r,
            "media": media,
            "sigma": sigma,
            "z": z,
            "cruce_bajo": cruce_bajo,
            "cruce_alto": cruce_alto,
            "cruce_reciente_bajo": cruce_reciente_bajo,
            "cruce_reciente_alto": cruce_reciente_alto,
        },
        index=close_a.index,
    )


def generate_signals(df_a, df_b, ventana, z_entrada, z_stop, d, max_barras):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_stop, d, max_barras)

    idx = ind.index
    z = ind["z"].to_numpy()
    cruce_reciente_bajo = ind["cruce_reciente_bajo"].to_numpy()
    cruce_reciente_alto = ind["cruce_reciente_alto"].to_numpy()

    entradas_largo = np.zeros(len(idx), dtype=bool)
    salidas_largo = np.zeros(len(idx), dtype=bool)
    entradas_corto = np.zeros(len(idx), dtype=bool)
    salidas_corto = np.zeros(len(idx), dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            # Spread barato y el desacople es reciente -> largo el spread
            if zi < -z_entrada and cruce_reciente_bajo[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            # Spread caro y el desacople es reciente -> corto el spread
            elif zi > z_entrada and cruce_reciente_alto[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            reversion = zi >= 0.0
            stop = zi < -z_stop
            tiempo_agotado = barras_en_posicion >= max_barras
            if reversion or stop or tiempo_agotado:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            reversion = zi <= 0.0
            stop = zi > z_stop
            tiempo_agotado = barras_en_posicion >= max_barras
            if reversion or stop or tiempo_agotado:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )