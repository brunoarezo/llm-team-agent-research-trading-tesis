import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rapida_n": (5, 30, "int"),
    "lenta_n": (20, 100, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, rapida_n, lenta_n, k_sigma, hold_max):
    close = df["close"]

    sma_rapida = close.rolling(rapida_n).mean()
    sma_lenta = close.rolling(lenta_n).mean()

    # Retornos porcentuales barra a barra y su dispersión sobre la ventana
    # rápida (solo información pasada, sin centrar la ventana).
    retornos = close.pct_change()
    vol_retornos = retornos.rolling(rapida_n).std()

    # Banda inferior de volatilidad expresada en unidades de precio:
    # media rápida menos k_sigma desviaciones típicas de retorno, escaladas
    # al nivel de precio de la propia media rápida.
    banda_inferior = sma_rapida * (1.0 - k_sigma * vol_retornos)

    # Distancia del cierre a la media rápida medida en sigmas (para
    # diagnóstico / inspección, no se usa directamente en la señal).
    dist_sigma = (close - sma_rapida) / (sma_rapida * vol_retornos)

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "vol_retornos": vol_retornos,
            "banda_inferior": banda_inferior,
            "dist_sigma": dist_sigma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rapida_n, lenta_n, k_sigma, hold_max):
    ind = indicators(df, rapida_n, lenta_n, k_sigma, hold_max)
    close = df["close"]

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    banda_inferior = ind["banda_inferior"]

    tendencia_ok = sma_rapida > sma_lenta
    retroceso_moderado = close < banda_inferior
    sin_perforar_lenta = close > sma_lenta

    cond_entrada = tendencia_ok & retroceso_moderado & sin_perforar_lenta

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    sma_rapida_v = sma_rapida.values
    sma_lenta_v = sma_lenta.values
    cond_entrada_v = cond_entrada.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if np.isnan(sma_rapida_v[i]) or np.isnan(sma_lenta_v[i]):
            continue

        if not en_posicion:
            if cond_entrada_v[i]:
                entries.iat[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            vuelve_a_media = close_v[i] > sma_rapida_v[i]
            tiempo_agotado = barras_en_posicion >= hold_max
            invalida_tendencia = close_v[i] < sma_lenta_v[i]

            if vuelve_a_media or tiempo_agotado or invalida_tendencia:
                exits.iat[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits