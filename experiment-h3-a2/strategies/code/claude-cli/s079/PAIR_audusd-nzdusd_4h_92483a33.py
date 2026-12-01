import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_media, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    desv = spread.rolling(window=n_media, min_periods=n_media).std()

    z = (spread - media) / desv

    media_a = log_a.rolling(window=n_media, min_periods=n_media).mean()
    media_b = log_b.rolling(window=n_media, min_periods=n_media).mean()

    desvio_a = (log_a - media_a).abs()
    desvio_b = (log_b - media_b).abs()

    pata_a_domina = desvio_a > desvio_b

    df = pd.DataFrame(index=df_a.index)
    df["log_a"] = log_a
    df["log_b"] = log_b
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["desvio_a"] = desvio_a
    df["desvio_b"] = desvio_b
    df["pata_a_domina"] = pata_a_domina

    return df


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, hold_max):
    df = indicators(df_a, df_b, n_media, z_entrada, z_salida, hold_max)

    z = df["z"]
    pata_a_domina = df["pata_a_domina"]
    valido = z.notna()

    cond_barato = (z <= -z_entrada) & pata_a_domina & valido
    cond_caro = (z >= z_entrada) & pata_a_domina & valido
    cond_cierre = (z.abs() <= z_salida) & valido

    n = len(df)
    entradas_largo = pd.Series(False, index=df.index)
    salidas_largo = pd.Series(False, index=df.index)
    entradas_corto = pd.Series(False, index=df.index)
    salidas_corto = pd.Series(False, index=df.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_cierre_arr = cond_cierre.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_barato_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            debe_salir = cond_cierre_arr[i] or (barras_en_posicion >= hold_max)
            if debe_salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto