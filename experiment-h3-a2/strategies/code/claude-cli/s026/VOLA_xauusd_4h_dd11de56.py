import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "squeeze_pct": (10.0, 40.0, "float"),
    "range_len": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_len, squeeze_pct, range_len):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Percentil de la ATR actual respecto a sus ultimos 200 valores,
    # calculado unicamente con datos hasta la barra actual (rolling, sin centrar).
    lookback = 200
    atr_percentile = atr.rolling(lookback, min_periods=atr_len).apply(
        lambda x: (x <= x[-1]).sum() / len(x) * 100.0, raw=True
    )

    squeeze = atr_percentile < squeeze_pct

    range_high = df["high"].rolling(range_len, min_periods=range_len).max()
    range_low = df["low"].rolling(range_len, min_periods=range_len).min()
    range_ma = df["close"].rolling(range_len, min_periods=range_len).mean()

    vol_median = df["volume"].rolling(range_len, min_periods=range_len).median()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["squeeze"] = squeeze
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_ma"] = range_ma
    out["vol_median"] = vol_median
    return out


def generate_signals(df, atr_len, squeeze_pct, range_len):
    ind = indicators(df, atr_len, squeeze_pct, range_len)

    # Ruptura: cierre supera el maximo de las ultimas range_len barras
    # (excluyendo la barra actual, usando el rango calculado hasta la barra previa).
    prior_range_high = ind["range_high"].shift(1)
    breakout = df["close"] > prior_range_high

    # Compresion confirmada en la barra previa (evita usar la compresion de la
    # propia barra de ruptura, que ya se ha expandido).
    was_squeezed = ind["squeeze"].shift(1).fillna(False).astype(bool)

    # Filtro de participacion: volumen de la barra de ruptura por encima de la
    # mediana de las ultimas range_len barras (excluyendo la barra actual).
    prior_vol_median = ind["vol_median"].shift(1)
    participation_ok = df["volume"] > prior_vol_median

    entries = breakout & was_squeezed & participation_ok
    entries = entries.fillna(False).astype(bool)

    # Salidas: cierre por debajo del minimo de las ultimas range_len barras
    # (trailing stop) o por debajo de la media movil de range_len barras.
    prior_range_low = ind["range_low"].shift(1)
    prior_range_ma = ind["range_ma"].shift(1)

    exits = (df["close"] < prior_range_low) | (df["close"] < prior_range_ma)
    exits = exits.fillna(False).astype(bool)

    return entries, exits