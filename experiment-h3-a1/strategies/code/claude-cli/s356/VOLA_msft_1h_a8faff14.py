import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_bb": (10, 40, "int"),
    "vent_pct": (30, 150, "int"),
    "pct_squeeze": (5.0, 40.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vent_bb, vent_pct, pct_squeeze, hold_max):
    close = df["close"]

    media = close.rolling(vent_bb).mean()
    desv = close.rolling(vent_bb).std()
    ancho = (desv * 2) / media

    pct_rank = ancho.rolling(vent_pct).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    max_prev = close.shift(1).rolling(vent_bb).max()

    out = pd.DataFrame(index=df.index)
    out["ancho_bandas"] = ancho
    out["pct_rank_ancho"] = pct_rank
    out["media_movil"] = media
    out["max_previo"] = max_prev
    return out


def generate_signals(df, vent_bb, vent_pct, pct_squeeze, hold_max):
    close = df["close"]
    ind = indicators(df, vent_bb, vent_pct, pct_squeeze, hold_max)

    squeeze_prev = ind["pct_rank_ancho"].shift(1) < pct_squeeze
    ruptura = close > ind["max_previo"]

    entries = (squeeze_prev & ruptura).fillna(False)

    below_media = close < ind["media_movil"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if bool(below_media.iloc[i]) or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0

        if not in_pos and bool(entries.iloc[i]):
            in_pos = True
            bars_in_pos = 0

    return entries, exits