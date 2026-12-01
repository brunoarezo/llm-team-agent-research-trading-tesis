import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rapida": (5, 30, "int"),
    "ventana_lenta": (20, 80, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "salida_barras": (5, 40, "int"),
}


def indicators(df, ventana_rapida, ventana_lenta, mult_vol, salida_barras):
    close = df["close"]
    volume = df["volume"]

    sma_rapida = close.rolling(window=ventana_rapida, min_periods=ventana_rapida).mean()
    sma_lenta = close.rolling(window=ventana_lenta, min_periods=ventana_lenta).mean()

    vol_media_previa = volume.shift(1).rolling(
        window=ventana_lenta, min_periods=ventana_lenta
    ).mean()
    vol_ratio = volume / vol_media_previa

    min_salida_previo = close.shift(1).rolling(
        window=salida_barras, min_periods=salida_barras
    ).min()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["vol_media_previa"] = vol_media_previa
    out["vol_ratio"] = vol_ratio
    out["min_salida_previo"] = min_salida_previo
    out["tendencia_alcista"] = (close > sma_lenta) & (sma_rapida > sma_lenta)

    return out


def generate_signals(df, ventana_rapida, ventana_lenta, mult_vol, salida_barras):
    close = df["close"]
    ind = indicators(df, ventana_rapida, ventana_lenta, mult_vol, salida_barras)

    confirmacion_volumen = ind["vol_ratio"] > mult_vol

    entradas = (
        (close > ind["sma_lenta"])
        & (ind["sma_rapida"] > ind["sma_lenta"])
        & confirmacion_volumen
    ).fillna(False)

    cruce_bajista = (ind["sma_rapida"] < ind["sma_lenta"]) & (
        ind["sma_rapida"].shift(1) >= ind["sma_lenta"].shift(1)
    )
    rotura_minimos = close < ind["min_salida_previo"]

    salidas = (cruce_bajista | rotura_minimos).fillna(False)

    return entradas, salidas