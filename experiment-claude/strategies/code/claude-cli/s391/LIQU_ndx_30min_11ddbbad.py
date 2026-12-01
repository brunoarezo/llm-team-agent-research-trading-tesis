import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "umbral_pos": (0.05, 0.35, "float"),
    "umbral_act": (1.1, 3.5, "float"),
    "vol_win": (20, 80, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, n, umbral_pos, umbral_act, vol_win, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rolling_max = high.rolling(n, min_periods=n).max()
    rolling_min = low.rolling(n, min_periods=n).min()
    rango_n = rolling_max - rolling_min

    pos = (close - rolling_min) / rango_n.replace(0, np.nan)

    vol_media = volume.rolling(vol_win, min_periods=vol_win).mean()
    act = volume / vol_media.replace(0, np.nan)

    ret_barra = close.pct_change()

    salida_win = max(int(round(n * 1.5)), 2)
    media_salida = close.rolling(salida_win, min_periods=salida_win).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["pos"] = pos
    out["act"] = act
    out["ret_barra"] = ret_barra
    out["media_salida"] = media_salida
    return out


def generate_signals(df, n, umbral_pos, umbral_act, vol_win, hold_max):
    ind = indicators(df, n, umbral_pos, umbral_act, vol_win, hold_max)
    close = df["close"]

    pos = ind["pos"]
    act = ind["act"]
    ret_barra = ind["ret_barra"]
    media_salida = ind["media_salida"]

    cond_pos = pos < umbral_pos
    cond_act = act > umbral_act
    cond_ret = ret_barra < 0

    raw_entry = (cond_pos & cond_act & cond_ret).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    close_vals = close.values
    media_vals = media_salida.values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            close_above_media = (
                not math.isnan(media_vals[i]) and close_vals[i] > media_vals[i]
            )
            if close_above_media or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits