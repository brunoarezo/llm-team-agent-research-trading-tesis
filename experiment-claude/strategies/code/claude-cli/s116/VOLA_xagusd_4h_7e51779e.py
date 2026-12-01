import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "m": (1.5, 3.5, "float"),
    "atr_n": (5, 25, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, m, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n).mean()
    desv = close.rolling(n).std()
    banda_inf = media - m * desv

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(atr_n)

    dos_cierres_bajo_banda = (close < banda_inf) & (close.shift(1) < banda_inf.shift(1))
    rango_contrayendose = atr < atr_prev

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inf"] = banda_inf
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["dos_cierres_bajo_banda"] = dos_cierres_bajo_banda
    out["rango_contrayendose"] = rango_contrayendose
    return out


def generate_signals(df, n, m, atr_n, hold_max):
    ind = indicators(df, n, m, atr_n, hold_max)
    close = df["close"]
    media = ind["media"]

    entries = (ind["dos_cierres_bajo_banda"] & ind["rango_contrayendose"]).fillna(False)

    cruce_al_alza = (close > media) & (close.shift(1) <= media.shift(1))
    cruce_al_alza = cruce_al_alza.fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_al_alza.to_numpy()
    exits_arr = np.zeros(n_rows, dtype=bool)

    for i in range(n_rows):
        if in_position:
            bars_in_trade += 1
            if cruce_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits