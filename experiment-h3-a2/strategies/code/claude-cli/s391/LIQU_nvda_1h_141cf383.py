import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.10, 0.40, "float"),
    "rango_min_mult": (0.8, 2.5, "float"),
    "ventana_rango": (10, 100, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, pos_max, rango_min_mult, ventana_rango, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    pos = (close - low) / rng.replace(0.0, np.nan)
    pos = pos.fillna(0.5)

    rango_rel = rng / close

    rango_rel_media = rango_rel.rolling(window=ventana_rango, min_periods=ventana_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["rango_rel"] = rango_rel
    out["rango_rel_media"] = rango_rel_media
    out["pos_prev"] = pos.shift(1)
    return out


def generate_signals(df, pos_max, rango_min_mult, ventana_rango, hold_max):
    ind = indicators(df, pos_max, rango_min_mult, ventana_rango, hold_max)

    pos = ind["pos"]
    pos_prev = ind["pos_prev"]
    rango_rel = ind["rango_rel"]
    rango_rel_media = ind["rango_rel_media"]

    cond_estructura = (pos < pos_max) & (pos_prev < pos_max)
    cond_concesion = rango_rel > (rango_min_mult * rango_rel_media)

    entry_signal = (cond_estructura & cond_concesion).fillna(False)
    exit_signal_cond = (pos > 0.5).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_cond.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits