import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 150, "int"),      # ventana de la media de tendencia (larga)
    "slope_n": (3, 15, "int"),     # barras sobre las que la media debe venir subiendo
    "pull_n": (2, 8, "int"),       # cierres bajistas consecutivos exigidos (retroceso superficial)
    "hold_max": (5, 60, "int"),    # barras máximas de permanencia en la operación
}


def indicators(df, ma_n, slope_n, pull_n, hold_max):
    close = df["close"]

    # Media de tendencia y su pendiente reciente (causales: solo pasado + presente)
    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    sma_diff_pos = (sma.diff() > 0).astype(float)
    sma_rising_count = sma_diff_pos.rolling(slope_n, min_periods=slope_n).sum()

    # Precio por encima de la media
    above_sma = (close > sma).astype(float)
    above_sma_window_min = above_sma.rolling(pull_n + 1, min_periods=pull_n + 1).min()

    # Racha de cierres bajistas consecutivos, calculada solo con datos ya cerrados
    down = (close < close.shift(1)).astype(float)
    reset_groups = (down == 0).cumsum()
    down_streak = down.groupby(reset_groups).cumsum()

    # Nivel de referencia para la reanudación de tendencia: máximo de las
    # pull_n+2 barras PREVIAS a la barra actual (no incluye la barra actual)
    prior_max = close.shift(1).rolling(pull_n + 2, min_periods=pull_n + 2).max()

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_rising_count": sma_rising_count,
            "above_sma": above_sma,
            "above_sma_window_min": above_sma_window_min,
            "down_streak": down_streak,
            "prior_max": prior_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, slope_n, pull_n, hold_max):
    ind = indicators(df, ma_n, slope_n, pull_n, hold_max)
    close = df["close"]
    sma = ind["sma"]

    entry_cond = (
        (ind["sma_rising_count"] == slope_n)
        & (close > sma)
        & (ind["down_streak"] == pull_n)
        & (ind["above_sma_window_min"] == 1)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma.values
    entry_vals = entry_cond.values
    prior_max_vals = ind["prior_max"].values

    in_position = False
    bars_in_trade = 0
    exit_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_vals[i] and not np.isnan(prior_max_vals[i]) and not np.isnan(sma_vals[i]):
                in_position = True
                entries[i] = True
                bars_in_trade = 0
                exit_level = prior_max_vals[i]
                continue
        else:
            bars_in_trade += 1
            cond_resume = close_vals[i] > exit_level
            cond_lose_trend = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            cond_hold = bars_in_trade >= hold_max
            if cond_resume or cond_lose_trend or cond_hold:
                exits[i] = True
                in_position = False
                exit_level = np.nan
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s