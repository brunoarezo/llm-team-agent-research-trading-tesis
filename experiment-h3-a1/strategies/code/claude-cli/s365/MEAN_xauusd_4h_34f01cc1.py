import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "rango_mult": (1.2, 3.0, "float"),
    "pos_max": (0.1, 0.4, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_len, rango_mult, pos_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_media = rango.rolling(window=atr_len, min_periods=atr_len).mean()
    rango_media_prev = rango_media.shift(1)

    denom = (high - low).replace(0, np.nan)
    pos = (close - low) / denom

    close_hace_n = close.shift(atr_len)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media_prev"] = rango_media_prev
    out["pos"] = pos
    out["close_hace_n"] = close_hace_n
    out["rango_mult_umbral"] = rango_media_prev * rango_mult
    return out


def generate_signals(df, atr_len, rango_mult, pos_max, hold_max):
    ind = indicators(df, atr_len, rango_mult, pos_max, hold_max)

    high = df["high"]
    close = df["close"]

    cond_expansion = ind["rango"] > ind["rango_mult_umbral"]
    cond_capitulacion = ind["pos"] < pos_max
    cond_debilidad = close < ind["close_hace_n"]

    raw_entry = (cond_expansion & cond_capitulacion & cond_debilidad).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close.iloc[i] > entry_high or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_high = high.iloc[i]

    return entries, exits