import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ratio_contraccion": (0.3, 0.9, "float"),
    "rango_n": (5, 40, "int"),
    "hold_max": (3, 20, "int"),
    "umbral_expansion": (1.5, 3.5, "float"),
}


def indicators(df, atr_n, ratio_contraccion, rango_n, hold_max, umbral_expansion):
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
    atr = tr.rolling(atr_n).mean()

    # Rango de las últimas 2 barras cerradas (incluida la actual, ya cerrada)
    range_2 = high.rolling(2).max() - low.rolling(2).min()
    contraction = range_2 < (ratio_contraccion * atr)

    roll_high = high.rolling(rango_n).max()
    roll_low = low.rolling(rango_n).min()
    roll_range = roll_high - roll_low
    lower_third = roll_low + roll_range / 3.0
    median_level = roll_low + roll_range / 2.0

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["range_2"] = range_2
    out["contraction"] = contraction.astype(float)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["roll_range"] = roll_range
    out["lower_third"] = lower_third
    out["median_level"] = median_level
    out["expansion_umbral"] = umbral_expansion * atr
    return out


def generate_signals(df, atr_n, ratio_contraccion, rango_n, hold_max, umbral_expansion):
    ind = indicators(df, atr_n, ratio_contraccion, rango_n, hold_max, umbral_expansion)

    close = df["close"].to_numpy()
    contraction = ind["contraction"].to_numpy()
    lower_third = ind["lower_third"].to_numpy()
    median_level = ind["median_level"].to_numpy()
    tr = ind["tr"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if np.isnan(atr[i]) or np.isnan(lower_third[i]) or np.isnan(median_level[i]):
            continue

        if in_position:
            bars_in_pos += 1
            reversion_completa = close[i] > median_level[i]
            tiempo_agotado = bars_in_pos >= hold_max
            expansion_regimen = tr[i] > umbral_expansion * atr[i]

            if reversion_completa or tiempo_agotado or expansion_regimen:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if contraction[i] and close[i] <= lower_third[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits