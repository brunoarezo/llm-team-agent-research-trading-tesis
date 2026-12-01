import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_bars": (10, 80, "int"),
    "squeeze_bars": (5, 40, "int"),
    "squeeze_ratio": (0.4, 1.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_bars": (5, 30, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, donchian_bars, squeeze_bars, squeeze_ratio, vol_mult, exit_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # True range / ATR base (periodo fijo corto, no es parámetro libre)
    tr = _true_range(df)
    atr = tr.rolling(14, min_periods=14).mean()

    # Nivel de ruptura: máximo de las últimas donchian_bars barras,
    # EXCLUYENDO la barra actual (shift(1)).
    donchian_high = high.rolling(donchian_bars, min_periods=donchian_bars).max().shift(1)

    # Compresión previa: ATR medio corto vs ATR medio largo, confirmada
    # sobre barras YA CERRADAS antes de la barra de ruptura (shift(1) en
    # ambas medias). Esto evita que la propia barra de ruptura -que amplía
    # el rango- contamine la medición de compresión y anule la condición.
    atr_short_ma = atr.rolling(squeeze_bars, min_periods=squeeze_bars).mean().shift(1)
    atr_long_ma = atr.rolling(squeeze_bars * 4, min_periods=squeeze_bars * 4).mean().shift(1)
    squeeze_ratio_val = atr_short_ma / atr_long_ma.replace(0, np.nan)

    # Media de volumen de tics de las últimas squeeze_bars barras,
    # excluyendo la barra actual.
    vol_ma = volume.rolling(squeeze_bars, min_periods=squeeze_bars).mean().shift(1)
    vol_ratio_val = volume / vol_ma.replace(0, np.nan)

    # Nivel de salida por retroceso: nivel de ruptura menos 1 ATR.
    retrace_level = donchian_high - atr

    # Mínimo de salida: mínimo de las últimas exit_bars barras,
    # excluyendo la barra actual.
    exit_low = low.rolling(exit_bars, min_periods=exit_bars).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "donchian_high": donchian_high,
            "atr_short_ma": atr_short_ma,
            "atr_long_ma": atr_long_ma,
            "squeeze_ratio_val": squeeze_ratio_val,
            "vol_ma": vol_ma,
            "vol_ratio_val": vol_ratio_val,
            "retrace_level": retrace_level,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_bars, squeeze_bars, squeeze_ratio, vol_mult, exit_bars):
    ind = indicators(df, donchian_bars, squeeze_bars, squeeze_ratio, vol_mult, exit_bars)
    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["donchian_high"]
    compressed = ind["squeeze_ratio_val"] < squeeze_ratio
    vol_spike = volume > (vol_mult * ind["vol_ma"])

    entries = (breakout & compressed & vol_spike).fillna(False)

    exit_breakdown = close < ind["exit_low"]
    exit_retrace = close < ind["retrace_level"]
    exits = (exit_breakdown | exit_retrace).fillna(False)

    return entries, exits