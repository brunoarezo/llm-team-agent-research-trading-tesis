import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 20, "int"),
    "ma_media": (15, 50, "int"),
    "ma_lenta": (40, 120, "int"),
}


def indicators(df, ma_rapida, ma_media, ma_lenta):
    sma_rapida = df["close"].rolling(window=ma_rapida, min_periods=ma_rapida).mean()
    sma_media = df["close"].rolling(window=ma_media, min_periods=ma_media).mean()
    sma_lenta = df["close"].rolling(window=ma_lenta, min_periods=ma_lenta).mean()

    estructura_alcista = (sma_media > sma_lenta).astype(int)
    close_sobre_lenta = (df["close"] > sma_lenta).astype(int)
    close_sobre_rapida = (df["close"] > sma_rapida).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_media"] = sma_media
    out["sma_lenta"] = sma_lenta
    out["estructura_alcista"] = estructura_alcista
    out["close_sobre_lenta"] = close_sobre_lenta
    out["close_sobre_rapida"] = close_sobre_rapida
    return out


def generate_signals(df, ma_rapida, ma_media, ma_lenta):
    ind = indicators(df, ma_rapida, ma_media, ma_lenta)

    sma_rapida = ind["sma_rapida"]
    sma_media = ind["sma_media"]
    sma_lenta = ind["sma_lenta"]

    condiciones_base = (
        (df["close"] > sma_lenta)
        & (sma_media > sma_lenta)
        & (df["close"] > sma_rapida)
    )

    close_sobre_rapida_actual = df["close"] > sma_rapida
    close_sobre_rapida_previo = close_sobre_rapida_actual.shift(1).fillna(False)
    cruce_al_alza_rapida = close_sobre_rapida_actual & (~close_sobre_rapida_previo)

    entries = (condiciones_base & cruce_al_alza_rapida).fillna(False)

    salida_por_rapida = df["close"] < sma_rapida
    salida_por_estructura = sma_media < sma_lenta

    exits = (salida_por_rapida | salida_por_estructura).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits