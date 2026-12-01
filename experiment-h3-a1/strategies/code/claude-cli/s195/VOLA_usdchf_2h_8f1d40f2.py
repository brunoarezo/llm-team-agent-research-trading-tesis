import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 50, "int"),
    "k_exp": (1.0, 2.5, "float"),
    "absorcion": (0.4, 0.9, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, k_exp, absorcion, hold_max):
    atr_n = int(round(atr_n))

    rango = df["high"] - df["low"]

    # ATR calculado únicamente con barras hasta t-1 (shift antes del rolling)
    atr = rango.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    rango_safe = rango.replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rango_safe
    close_position = close_position.fillna(0.5)

    atr_safe = atr.replace(0, np.nan)
    expansion_ratio = rango / atr_safe

    out = pd.DataFrame(
        {
            "rango": rango,
            "atr": atr,
            "expansion_ratio": expansion_ratio,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_exp, absorcion, hold_max):
    atr_n = int(round(atr_n))
    hold_max = int(round(hold_max))

    ind = indicators(df, atr_n, k_exp, absorcion, hold_max)

    bearish = df["close"] < df["open"]
    entry_cond = (
        (ind["expansion_ratio"] > k_exp)
        & bearish
        & (ind["close_position"] > absorcion)
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].values
    high_vals = df["high"].values
    cond_vals = entry_cond.values

    in_position = False
    entry_high = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > entry_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_high = 0.0
                bars_held = 0
        else:
            if cond_vals[i]:
                entries[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits