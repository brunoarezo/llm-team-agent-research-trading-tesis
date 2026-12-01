import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (30, 80, "int"),
    "canal_salida_frac": (0.2, 0.6, "float"),
    "media_larga": (30, 100, "int"),
    "pendiente_lag_frac": (0.3, 0.7, "float"),
}


def indicators(df, canal_entrada, canal_salida_frac, media_larga, pendiente_lag_frac):
    canal_salida = max(2, int(round(canal_entrada * canal_salida_frac)))
    lag = max(1, int(round(media_larga * pendiente_lag_frac)))

    close = df["close"]

    donchian_high = close.shift(1).rolling(window=canal_entrada, min_periods=canal_entrada).max()
    donchian_low = close.shift(1).rolling(window=canal_salida, min_periods=canal_salida).min()

    sma_larga = close.rolling(window=media_larga, min_periods=media_larga).mean()
    sma_larga_lag = sma_larga.shift(lag)
    pendiente = sma_larga - sma_larga_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_larga"] = sma_larga
    out["sma_larga_lag"] = sma_larga_lag
    out["pendiente"] = pendiente

    return out


def generate_signals(df, canal_entrada, canal_salida_frac, media_larga, pendiente_lag_frac):
    ind = indicators(df, canal_entrada, canal_salida_frac, media_larga, pendiente_lag_frac)

    close = df["close"]

    pendiente_positiva = ind["pendiente"] > 0
    pendiente_negativa = ind["pendiente"] < 0

    ruptura_alcista = close > ind["donchian_high"]
    ruptura_bajista = close < ind["donchian_low"]

    entries = (ruptura_alcista & pendiente_positiva).fillna(False)
    exits = (ruptura_bajista | pendiente_negativa).fillna(False)

    return entries, exits