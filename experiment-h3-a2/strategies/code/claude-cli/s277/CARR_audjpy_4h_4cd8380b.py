import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_larga": (50, 200, "int"),
    "retroceso_n": (2, 15, "int"),
    "atr_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ancla_larga, retroceso_n, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_ancla = close.rolling(ancla_larga).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n).mean()
    atr_median100 = atr.rolling(100).median()

    # máximo de las retroceso_n barras anteriores a la barra previa (sin la barra actual)
    prior_max_retroceso = close.shift(2).rolling(retroceso_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_ancla"] = sma_ancla
    out["atr"] = atr
    out["atr_median100"] = atr_median100
    out["prior_max_retroceso"] = prior_max_retroceso
    out["close_vs_sma"] = close - sma_ancla
    out["prev_close_vs_prior_max"] = prev_close - prior_max_retroceso
    return out


def generate_signals(df, ancla_larga, retroceso_n, atr_n, hold_max):
    ind = indicators(df, ancla_larga, retroceso_n, atr_n, hold_max)

    close = df["close"]
    sma_ancla = ind["sma_ancla"]
    atr = ind["atr"]
    atr_median100 = ind["atr_median100"]
    prior_max_retroceso = ind["prior_max_retroceso"]
    prev_close = close.shift(1)

    above = (close > sma_ancla).fillna(False)
    above_prev1 = above.shift(1).fillna(False)
    above_prev2 = above.shift(2).fillna(False)
    sustained3 = above & above_prev1 & above_prev2

    pullback_cerrado = (prev_close < prior_max_retroceso).fillna(False)

    atr_contraido = (atr < atr_median100).fillna(False)

    entries = (sustained3 & pullback_cerrado & atr_contraido).fillna(False)

    exit_ancla = (close < sma_ancla).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_ancla_arr = exit_ancla.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_ancla_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits