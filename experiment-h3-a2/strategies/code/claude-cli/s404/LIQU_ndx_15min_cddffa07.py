import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 40, "int"),
    "banda_baja": (0.05, 0.30, "float"),
    "mult_vol": (0.4, 1.2, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, lookback, banda_baja, mult_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    roll_low = low.rolling(lookback).min()
    roll_high = high.rolling(lookback).max()
    rango = (roll_high - roll_low).replace(0, np.nan)

    rango_rel = (close - roll_low) / rango

    vol_mediana = volume.rolling(100).median()

    close_hace_n = close.shift(lookback)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["vol_mediana"] = vol_mediana
    out["volume"] = volume
    out["close_hace_n"] = close_hace_n
    out["close"] = close
    return out


def generate_signals(df, lookback, banda_baja, mult_vol, hold_max):
    ind = indicators(df, lookback, banda_baja, mult_vol, hold_max)

    rango_rel = ind["rango_rel"]
    vol_mediana = ind["vol_mediana"]
    volume = ind["volume"]
    close = ind["close"]
    close_hace_n = ind["close_hace_n"]

    cond_rango = rango_rel < banda_baja
    cond_volumen = volume < (mult_vol * vol_mediana)
    cond_caida = close < close_hace_n

    entries = (cond_rango & cond_volumen & cond_caida).fillna(False)

    cond_salida_rango = rango_rel > 0.55

    entries_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)

    cond_salida_rango_arr = cond_salida_rango.fillna(False).to_numpy()

    in_position = False
    bars_since_entry = 0
    entry_set = set(entries_idx.tolist())

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if cond_salida_rango_arr[i] or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

        if i in entry_set and not in_position:
            in_position = True
            bars_since_entry = 0

    return entries, exits