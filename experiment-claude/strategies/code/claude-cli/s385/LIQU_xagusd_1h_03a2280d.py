import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barrido": (5, 30, "int"),
    "n_filtro": (10, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_barrido, n_filtro, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    # Nivel L: minimo de los lows de las n_barrido barras previas a la actual
    # (excluye la barra actual, por eso shift(1))
    nivel_minimo = low.shift(1).rolling(window=n_barrido, min_periods=n_barrido).min()

    # Maximo de las n_barrido barras previas a la actual (usado en la salida)
    nivel_maximo = high.shift(1).rolling(window=n_barrido, min_periods=n_barrido).max()

    # Media simple de n_filtro barras (filtro de tendencia), sobre cierres
    # hasta la barra actual (no futura)
    media_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    barrido = (low < nivel_minimo).astype(float)
    recuperacion = (close > nivel_minimo).astype(float)
    cierre_alcista = (close > open_).astype(float)
    sobre_media = (close > media_filtro).astype(float)

    out = pd.DataFrame({
        "nivel_minimo": nivel_minimo,
        "nivel_maximo": nivel_maximo,
        "media_filtro": media_filtro,
        "barrido": barrido,
        "recuperacion": recuperacion,
        "cierre_alcista": cierre_alcista,
        "sobre_media": sobre_media,
    }, index=df.index)

    return out


def generate_signals(df, n_barrido, n_filtro, hold_max):
    ind = indicators(df, n_barrido, n_filtro, hold_max)

    low = df["low"]
    close = df["close"]

    condicion_entrada = (
        (ind["barrido"] > 0)
        & (ind["recuperacion"] > 0)
        & (ind["cierre_alcista"] > 0)
        & (ind["sobre_media"] > 0)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    low_entrada = np.nan
    objetivo_salida = np.nan
    barras_en_posicion = 0

    cond_arr = condicion_entrada.values
    close_arr = close.values
    low_arr = low.values
    nivel_maximo_arr = ind["nivel_maximo"].values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            condicion_objetivo = close_arr[i] > objetivo_salida if not np.isnan(objetivo_salida) else False
            condicion_invalidacion = close_arr[i] < low_entrada
            condicion_tiempo = barras_en_posicion >= hold_max

            if condicion_objetivo or condicion_invalidacion or condicion_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                low_entrada = np.nan
                objetivo_salida = np.nan
                barras_en_posicion = 0
        else:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada_idx = i
                low_entrada = low_arr[i]
                objetivo_salida = nivel_maximo_arr[i]
                barras_en_posicion = 0

    return entries, exits