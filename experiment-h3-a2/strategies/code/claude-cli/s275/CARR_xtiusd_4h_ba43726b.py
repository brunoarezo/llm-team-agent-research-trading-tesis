import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 250, "int"),
    "n": (5, 40, "int"),
    "contrac": (0.4, 1.0, "float"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, ma_largo, n, contrac, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_n = tr.rolling(n, min_periods=n).mean()
    vol_media_n = volume.rolling(n, min_periods=n).mean()

    umbral_contraccion = contrac * atr_n

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["tr"] = tr
    out["atr_n"] = atr_n
    out["umbral_contraccion"] = umbral_contraccion
    out["vol_media_n"] = vol_media_n
    out["volume"] = volume
    return out


def generate_signals(df, ma_largo, n, contrac, stop_atr):
    ind = indicators(df, ma_largo, n, contrac, stop_atr)
    close = df["close"]

    tendencia_alcista = close > ind["sma_larga"]
    contraccion_rango = ind["tr"] < ind["umbral_contraccion"]
    contraccion_actividad = ind["volume"] < ind["vol_media_n"]

    datos_validos = (
        ind["sma_larga"].notna()
        & ind["atr_n"].notna()
        & ind["vol_media_n"].notna()
    )

    entries = tendencia_alcista & contraccion_rango & contraccion_actividad & datos_validos
    entries = entries.fillna(False)

    salida_tendencia = close < ind["sma_larga"]

    entry_price = close.where(entries).ffill()
    atr_en_entrada = ind["atr_n"].where(entries).ffill()
    stop_price = entry_price - stop_atr * atr_en_entrada
    salida_stop = close < stop_price

    exits = (salida_tendencia | salida_stop).fillna(False)

    return entries, exits