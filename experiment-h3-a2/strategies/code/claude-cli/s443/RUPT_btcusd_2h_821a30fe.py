import pandas as pd
import numpy as np

PARAM_SPACE = {
    "day_lookback": (1, 8, "int"),
    "buffer_atr": (0.1, 1.5, "float"),
    "atr_window": (10, 100, "int"),
    "exit_lookback": (4, 35, "int"),
}


def _daily_prior_high(df, day_lookback):
    # Máximo diario calendario (UTC) de cada día, calculado solo con barras cerradas.
    daily_high = df["high"].resample("1D").max()
    # Rolling sobre días ya cerrados: tomamos los últimos day_lookback días.
    rolled = daily_high.rolling(window=day_lookback, min_periods=day_lookback).max()
    # Desplazamos un día: el valor disponible en el día D es el de los días anteriores a D.
    rolled = rolled.shift(1)
    # Propagamos hacia delante a la frecuencia intradía y alineamos con df.
    # reindex con el índice intradía usando asof-like merge: para cada timestamp,
    # usamos el valor del último día calendario cerrado previo.
    daily_level = rolled.reindex(df.index.normalize().unique()).ffill()
    level = daily_level.reindex(df.index.normalize())
    level.index = df.index
    level = level.ffill()
    return level


def indicators(df, day_lookback, buffer_atr, atr_window, exit_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_day_high = _daily_prior_high(df, day_lookback)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    entry_level = prior_day_high + buffer_atr * atr

    exit_channel_low = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    out = pd.DataFrame(
        {
            "prior_day_high": prior_day_high,
            "atr": atr,
            "entry_level": entry_level,
            "exit_channel_low": exit_channel_low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, day_lookback, buffer_atr, atr_window, exit_lookback):
    ind = indicators(df, day_lookback, buffer_atr, atr_window, exit_lookback)

    close = df["close"]

    entries = (close > ind["entry_level"]) & ind["entry_level"].notna()
    exits = (close < ind["exit_channel_low"]) & ind["exit_channel_low"].notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits