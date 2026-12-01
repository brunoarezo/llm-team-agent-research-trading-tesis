import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_rapido": (4, 10, "int"),
    "atr_lento": (20, 55, "int"),
    "ratio_entrada": (1.1, 2.2, "float"),
    "barras_max": (3, 14, "int"),
}


def _atr(df, periodo):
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
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, atr_rapido, atr_lento, ratio_entrada, barras_max):
    atr_r = _atr(df, atr_rapido)
    atr_l = _atr(df, atr_lento)
    ratio = atr_r / atr_l

    out = pd.DataFrame(index=df.index)
    out["atr_rapido"] = atr_r
    out["atr_lento"] = atr_l
    out["ratio"] = ratio
    out["ratio_prev1"] = ratio.shift(1)
    out["ratio_prev2"] = ratio.shift(2)
    return out


def generate_signals(df, atr_rapido, atr_lento, ratio_entrada, barras_max):
    ind = indicators(df, atr_rapido, atr_lento, ratio_entrada, barras_max)

    ratio_prev1 = ind["ratio_prev1"]
    ratio_prev2 = ind["ratio_prev2"]

    cond_expansion_activa = ratio_prev1 >= ratio_entrada
    cond_dejo_acelerar = ratio_prev1 < ratio_prev2

    raw_entry = (cond_expansion_activa & cond_dejo_acelerar).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= barras_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits