import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 40, "int"),
    "n_retro": (10, 60, "int"),
    "n_larga": (50, 400, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_corta, n_retro, n_larga, hold_bars):
    close = df["close"]
    low = df["low"]

    sma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()
    sma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    # Mínimo de las n_retro barras cerradas previas (sin incluir la barra actual)
    low_min_prev = low.shift(1).rolling(window=n_retro, min_periods=n_retro).min()

    out = pd.DataFrame(
        {
            "sma_corta": sma_corta,
            "sma_larga": sma_larga,
            "low_min_prev": low_min_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corta, n_retro, n_larga, hold_bars):
    ind = indicators(df, n_corta, n_retro, n_larga, hold_bars)
    close = df["close"]

    sma_corta = ind["sma_corta"]
    sma_larga = ind["sma_larga"]
    low_min_prev = ind["low_min_prev"]

    cond_entry = (
        (close < sma_corta)
        & (close < low_min_prev)
        & (close > sma_larga)
    ).fillna(False)

    cond_exit_recupera = (close > sma_corta).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    n = len(df)

    for i in range(n):
        if not in_position:
            if cond_entry.iat[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if cond_exit_recupera.iat[i] or bars_held >= hold_bars:
                exits.iat[i] = True
                in_position = False

    return entries, exits