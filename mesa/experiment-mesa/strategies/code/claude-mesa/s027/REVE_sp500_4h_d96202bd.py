import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_banda": (10, 40, "int"),
    "k_sigma": (0.6, 2.2, "float"),
    "hold": (8, 24, "int"),
}


def indicators(df, w_banda, k_sigma, hold):
    close = df["close"]
    low = df["low"]

    sma200 = close.rolling(window=200, min_periods=200).mean()

    sma_banda = close.rolling(window=w_banda, min_periods=w_banda).mean()
    ret = close.pct_change()
    std_banda = ret.rolling(window=w_banda, min_periods=w_banda).std()

    umbral_banda = sma_banda - k_sigma * std_banda * close.shift(0) * 0  # placeholder removed below

    # Umbral de descuento expresado en nivel de precio:
    # cierre <= media_banda - k_sigma * desviacion_tipica_de_retornos * media_banda
    # usamos la media de la banda como escala de nivel para convertir la
    # desviacion de retornos (relativa) a una distancia en precio.
    umbral_banda = sma_banda - k_sigma * std_banda * sma_banda

    min_decreciente = low < low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma200"] = sma200
    out["sma_banda"] = sma_banda
    out["std_banda"] = std_banda
    out["umbral_banda"] = umbral_banda
    out["min_decreciente"] = min_decreciente
    out["close"] = close
    out["low"] = low

    return out


def generate_signals(df, w_banda, k_sigma, hold):
    ind = indicators(df, w_banda, k_sigma, hold)

    close = df["close"]
    n = len(df)

    cond_bajo_media200 = close < ind["sma200"]
    cond_descuento = close <= ind["umbral_banda"]
    cond_min_decreciente = ind["min_decreciente"]

    señal_larga = (
        cond_bajo_media200.fillna(False)
        & cond_descuento.fillna(False)
        & cond_min_decreciente.fillna(False)
    )

    señal_larga = señal_larga.to_numpy(dtype=bool)

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            if i - barra_entrada >= hold:
                salidas[i] = True
                en_posicion = False
                barra_entrada = -1
            continue

        if i == 0:
            continue

        # señal evaluada al cierre de la barra anterior (t), ejecuta en
        # apertura de la barra inmediatamente siguiente operable (i)
        if señal_larga[i - 1]:
            entradas[i] = True
            en_posicion = True
            barra_entrada = i

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas