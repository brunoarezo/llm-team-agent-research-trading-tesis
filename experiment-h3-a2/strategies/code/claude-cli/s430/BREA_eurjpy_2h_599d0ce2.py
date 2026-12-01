import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_high": (15, 120, "int"),
    "squeeze_q": (0.1, 0.6, "float"),
    "rank_window": (150, 1200, "int"),
    "n_exit": (5, 80, "int"),
    "max_hold": (20, 300, "int"),
}


def indicators(df, n_high, squeeze_q, rank_window, n_exit, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de las n_high barras PREVIAS a la actual (shift(1) excluye la barra en curso).
    highest_high_prior = high.rolling(n_high).max().shift(1)
    lowest_low_prior_channel = low.rolling(n_high).min().shift(1)
    close_prior = close.shift(1)

    # Ancho del canal normalizado por precio, medido con información anterior a la barra actual.
    width_prior = (highest_high_prior - lowest_low_prior_channel) / close_prior

    # Umbral de compresión: cuantil rodante del ancho, usando solo valores ya conocidos.
    squeeze_threshold = width_prior.rolling(rank_window).quantile(squeeze_q)

    # Nivel de salida: mínimo de las n_exit barras previas (para el stop de rango).
    lowest_low_exit = low.rolling(n_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["width_prior"] = width_prior
    out["squeeze_threshold"] = squeeze_threshold
    out["highest_high_prior"] = highest_high_prior
    out["lowest_low_exit"] = lowest_low_exit
    return out


def generate_signals(df, n_high, squeeze_q, rank_window, n_exit, max_hold):
    ind = indicators(df, n_high, squeeze_q, rank_window, n_exit, max_hold)
    close = df["close"]

    squeeze_cond = ind["width_prior"] < ind["squeeze_threshold"]
    breakout_cond = close > ind["highest_high_prior"]
    entry_raw = (squeeze_cond & breakout_cond).fillna(False).to_numpy()

    exit_raw = (close < ind["lowest_low_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_raw[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits