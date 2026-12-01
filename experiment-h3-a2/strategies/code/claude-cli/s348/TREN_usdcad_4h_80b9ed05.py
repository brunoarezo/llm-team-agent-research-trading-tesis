import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (30, 150, "int"),
    "pendiente_lookback": (3, 20, "int"),
    "ventana_atr": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, ventana_larga, pendiente_lookback, ventana_atr, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_larga = close.rolling(ventana_larga).mean()
    pendiente = media_larga / media_larga.shift(pendiente_lookback) - 1

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ventana_atr).mean()

    max_close_desde_entrada = close.expanding().max()
    trailing_stop = max_close_desde_entrada - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["pendiente"] = pendiente
    out["atr"] = atr
    out["max_close_desde_entrada"] = max_close_desde_entrada
    out["trailing_stop"] = trailing_stop
    return out


def generate_signals(df, ventana_larga, pendiente_lookback, ventana_atr, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_larga = close.rolling(ventana_larga).mean()
    pendiente = media_larga / media_larga.shift(pendiente_lookback) - 1

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ventana_atr).mean()

    estado_alcista = (close > media_larga) & (pendiente > 0)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    max_close_en_posicion = -np.inf

    close_vals = close.values
    media_vals = media_larga.values
    atr_vals = atr.values
    estado_vals = estado_alcista.values

    for i in range(n):
        c = close_vals[i]
        m = media_vals[i]
        a = atr_vals[i]
        estado = estado_vals[i]

        if not en_posicion:
            if estado and not np.isnan(m) and not np.isnan(a):
                entradas.iloc[i] = True
                en_posicion = True
                max_close_en_posicion = c
        else:
            if c > max_close_en_posicion:
                max_close_en_posicion = c

            trailing_stop = max_close_en_posicion - atr_mult * a
            perdio_media = (not np.isnan(m)) and (c < m)
            toco_trailing = (not np.isnan(a)) and (c < trailing_stop)

            if toco_trailing or perdio_media:
                salidas.iloc[i] = True
                en_posicion = False
                max_close_en_posicion = -np.inf

    return entradas, salidas