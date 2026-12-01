import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_lookback": (1, 6, "int"),
    "buffer_atr": (0.0, 0.8, "float"),
    "exit_lookback": (5, 40, "int"),
}


def _weekly_prior_high(df, week_lookback):
    # Semana calendario (lunes=inicio) a la que pertenece cada barra
    week_id = df.index.to_period("W")
    # Máximo de high dentro de cada semana calendario
    weekly_high = df["high"].groupby(week_id).max()
    # La semana de referencia para la barra actual es la semana calendario
    # inmediatamente anterior (desplazada 1), tomando el máximo de las
    # últimas `week_lookback` semanas ya cerradas.
    weekly_high_shifted = weekly_high.shift(1)
    if week_lookback > 1:
        weekly_high_ref = weekly_high_shifted.rolling(
            window=week_lookback, min_periods=1
        ).max()
    else:
        weekly_high_ref = weekly_high_shifted

    # Propagar el nivel semanal (ya cerrado) a cada barra de la semana actual
    level = week_id.map(weekly_high_ref)
    level = pd.Series(level, index=df.index, dtype=float)
    return level


def _atr(df, period=50):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, week_lookback, buffer_atr, exit_lookback):
    prior_week_high = _weekly_prior_high(df, week_lookback)
    atr50 = _atr(df, 50)
    entry_level = prior_week_high + buffer_atr * atr50
    exit_level = df["low"].shift(1).rolling(
        window=exit_lookback, min_periods=exit_lookback
    ).min()

    out = pd.DataFrame(
        {
            "prior_week_high": prior_week_high,
            "atr50": atr50,
            "entry_level": entry_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_lookback, buffer_atr, exit_lookback):
    ind = indicators(df, week_lookback, buffer_atr, exit_lookback)

    close = df["close"]

    valid_entry = ind["entry_level"].notna()
    entries = (close > ind["entry_level"]) & valid_entry

    valid_exit = ind["exit_level"].notna()
    exits = (close < ind["exit_level"]) & valid_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits