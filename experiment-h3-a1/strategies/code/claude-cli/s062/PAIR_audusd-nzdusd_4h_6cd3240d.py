import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "k_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, k_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread en log-ratio (barras cerradas, sin adelanto de información)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)

    zscore = (spread - media) / desv_segura

    # retorno de la última barra cerrada de cada pata (frescura de la divergencia)
    ret_a = log_a.diff()
    ret_b = log_b.diff()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "ret_a": ret_a,
            "ret_b": ret_b,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, k_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, k_stop, hold_max)

    z = ind["zscore"].to_numpy()
    ret_a = ind["ret_a"].to_numpy()
    ret_b = ind["ret_b"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_trade = 0

    for i in range(n):
        zi = z[i]
        ra = ret_a[i]
        rb = ret_b[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            divergencia_fresca_larga = (not np.isnan(ra)) and (not np.isnan(rb)) and (ra < rb)
            divergencia_fresca_corta = (not np.isnan(ra)) and (not np.isnan(rb)) and (ra > rb)

            if zi < -umbral_z and divergencia_fresca_larga:
                entradas_largo[i] = True
                posicion = 1
                barras_en_trade = 0
            elif zi > umbral_z and divergencia_fresca_corta:
                entradas_corto[i] = True
                posicion = -1
                barras_en_trade = 0
        else:
            barras_en_trade += 1

            if posicion == 1:
                cruce_reversion = zi >= 0.0
                stop_dislocacion = zi < -k_stop
                tiempo_agotado = barras_en_trade >= hold_max
                if cruce_reversion or stop_dislocacion or tiempo_agotado:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_trade = 0
            elif posicion == -1:
                cruce_reversion = zi <= 0.0
                stop_dislocacion = zi > k_stop
                tiempo_agotado = barras_en_trade >= hold_max
                if cruce_reversion or stop_dislocacion or tiempo_agotado:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_trade = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )