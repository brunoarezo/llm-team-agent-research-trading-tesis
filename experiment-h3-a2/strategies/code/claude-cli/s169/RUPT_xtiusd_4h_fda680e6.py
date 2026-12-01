import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),
    "k_comp": (0.4, 0.95, "float"),
    "n_tend": (10, 60, "int"),
    "t_atr": (1.0, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_comp, k_comp, n_tend, t_atr, hold_max):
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

    n_largo = n_comp * 4  # ventana larga de referencia, claramente mayor que n_comp

    atr_comp = tr.rolling(n_comp).mean()
    atr_largo = tr.rolling(n_largo).mean()

    sma_tend = close.rolling(n_tend).mean()
    sma_tend_prev = sma_tend.shift(n_tend)

    highest_prev = high.rolling(n_comp).max().shift(1)
    lowest_prev = low.rolling(n_comp).min().shift(1)

    compresion = atr_comp < (k_comp * atr_largo)
    estructura = sma_tend > sma_tend_prev
    breakout = close > highest_prev

    out = pd.DataFrame(index=df.index)
    out["atr_comp"] = atr_comp
    out["atr_largo"] = atr_largo
    out["sma_tend"] = sma_tend
    out["sma_tend_prev"] = sma_tend_prev
    out["highest_prev"] = highest_prev
    out["lowest_prev"] = lowest_prev
    out["compresion"] = compresion.astype(float)
    out["estructura"] = estructura.astype(float)
    out["breakout"] = breakout.astype(float)
    return out


def generate_signals(df, n_comp, k_comp, n_tend, t_atr, hold_max):
    ind = indicators(df, n_comp, k_comp, n_tend, t_atr, hold_max)
    close = df["close"]
    n = len(df)

    candidate = (
        (ind["compresion"] > 0.5)
        & (ind["estructura"] > 0.5)
        & (ind["breakout"] > 0.5)
    ).values

    lowest_prev_vals = ind["lowest_prev"].values
    atr_comp_vals = ind["atr_comp"].values
    close_vals = close.values
    valid = (~pd.isna(ind["lowest_prev"]) & ~pd.isna(ind["atr_comp"])).values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_level = np.nan
    target_level = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if candidate[i] and valid[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                stop_level = lowest_prev_vals[i]
                target_level = close_vals[i] + t_atr * atr_comp_vals[i]
        else:
            bars_held += 1
            c = close_vals[i]
            if c < stop_level or c >= target_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits