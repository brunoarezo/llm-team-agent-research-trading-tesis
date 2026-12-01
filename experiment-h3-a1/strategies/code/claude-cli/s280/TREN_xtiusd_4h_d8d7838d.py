import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (10, 60, "int"),
    "m_exit": (5, 40, "int"),
    "ma_period": (50, 250, "int"),
}


def indicators(df, n_entry, m_exit, ma_period):
    close = df["close"]

    # Máximo de las últimas n_entry barras YA CERRADAS (excluye la barra actual)
    rolling_high_entry = close.shift(1).rolling(window=n_entry, min_periods=n_entry).max()

    # Mínimo de las últimas m_exit barras YA CERRADAS (excluye la barra actual)
    rolling_low_exit = close.shift(1).rolling(window=m_exit, min_periods=m_exit).min()

    # Media móvil larga sobre el cierre (usa hasta la barra actual, sin adelanto)
    ma_long = close.rolling(window=ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(
        {
            "close": close,
            "rolling_high_entry": rolling_high_entry,
            "rolling_low_exit": rolling_low_exit,
            "ma_long": ma_long,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entry, m_exit, ma_period):
    ind = indicators(df, n_entry, m_exit, ma_period)

    close = ind["close"]
    rolling_high_entry = ind["rolling_high_entry"]
    rolling_low_exit = ind["rolling_low_exit"]
    ma_long = ind["ma_long"]

    entries = (close > rolling_high_entry) & (close > ma_long)
    exits = (close < rolling_low_exit) | (close < ma_long)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits