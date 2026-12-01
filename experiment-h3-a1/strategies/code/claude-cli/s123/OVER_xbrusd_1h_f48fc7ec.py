import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (13, 23, "int"),
    "n_lookback": (5, 60, "int"),
    "descuento_min": (0.1, 3.0, "float"),
    "hold_bars": (1, 15, "int"),
    "atr_period": (5, 40, "int"),
}


def indicators(df, hora_corte, n_lookback, descuento_min, hold_bars, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rolling_max = high.rolling(n_lookback, min_periods=n_lookback).max()

    gap = rolling_max - close
    threshold = descuento_min * atr

    dayofweek = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    is_friday_cutoff = ((dayofweek == 4) & (hour == hora_corte)).astype(int)

    out = pd.DataFrame(
        {
            "atr": atr,
            "rolling_max": rolling_max,
            "gap": gap,
            "threshold": threshold,
            "is_friday_cutoff": is_friday_cutoff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_corte, n_lookback, descuento_min, hold_bars, atr_period):
    ind = indicators(
        df,
        hora_corte=hora_corte,
        n_lookback=n_lookback,
        descuento_min=descuento_min,
        hold_bars=hold_bars,
        atr_period=atr_period,
    )

    valid = ind["atr"].notna() & ind["rolling_max"].notna()
    descuento_suficiente = (ind["gap"] > ind["threshold"]) & valid

    entries = (ind["is_friday_cutoff"] == 1) & descuento_suficiente
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits