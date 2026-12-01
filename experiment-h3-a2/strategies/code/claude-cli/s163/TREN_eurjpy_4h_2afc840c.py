import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rapida": (5, 40, "int"),
    "n_lenta": (30, 150, "int"),
    "atr_n": (5, 30, "int"),
    "vol_lookback": (100, 400, "int"),
    "n_donchian": (5, 60, "int"),
}


def indicators(df, n_rapida, n_lenta, atr_n, vol_lookback, n_donchian):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    # Mediana causal: solo usa datos hasta la barra actual (rolling trailing).
    atr_pct_mediana = atr_pct.rolling(vol_lookback, min_periods=max(atr_n, 20)).median()

    # Nivel de Donchian calculado con barras PREVIAS (shift 1) para que el
    # nivel de trailing sea conocido antes de evaluar la barra actual.
    donchian_low = low.rolling(n_donchian, min_periods=n_donchian).min().shift(1)

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "atr": atr,
            "atr_pct": atr_pct,
            "atr_pct_mediana": atr_pct_mediana,
            "donchian_low": donchian_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, atr_n, vol_lookback, n_donchian):
    ind = indicators(df, n_rapida, n_lenta, atr_n, vol_lookback, n_donchian)
    close = df["close"]

    tendencia_alcista = (close > ind["sma_lenta"]) & (ind["sma_rapida"] > ind["sma_lenta"])
    volatilidad_contenida = ind["atr_pct"] < ind["atr_pct_mediana"]

    entries = (tendencia_alcista & volatilidad_contenida).fillna(False)

    ruptura_donchian = close < ind["donchian_low"]
    cae_bajo_lenta = close < ind["sma_lenta"]

    exits = (ruptura_donchian | cae_bajo_lenta).fillna(False)

    return entries, exits