import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (4, 40, "int"),
    "n_vol": (20, 120, "int"),
    "caida_z": (1.0, 4.0, "float"),
    "hold_max": (4, 96, "int"),
}


def indicators(df, n_caida, n_vol, caida_z, hold_max):
    close = df["close"]

    ret = close / close.shift(1) - 1
    vol = ret.rolling(n_vol).std().shift(1)

    caida = (close / close.shift(n_caida) - 1) / (vol * math.sqrt(n_caida))

    dow = df.index.dayofweek
    es_finde = pd.Series((dow == 5) | (dow == 6), index=df.index)

    close_ref = close.shift(n_caida)

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol": vol,
            "caida": caida,
            "es_finde": es_finde,
            "close_ref": close_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, n_vol, caida_z, hold_max):
    ind = indicators(df, n_caida, n_vol, caida_z, hold_max)

    caida = ind["caida"]
    es_finde = ind["es_finde"]
    close_ref = ind["close_ref"]
    close = df["close"]

    cond_entrada = es_finde & (caida < -caida_z) & caida.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_level = np.nan
    bars_held = 0

    cond_arr = cond_entrada.to_numpy()
    close_arr = close.to_numpy()
    ref_arr = close_ref.to_numpy()

    for i in range(n):
        exited_now = False
        if in_position:
            bars_held += 1
            if close_arr[i] > entry_level or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                exited_now = True

        if not in_position and not exited_now:
            if cond_arr[i] and not np.isnan(ref_arr[i]):
                entries[i] = True
                in_position = True
                entry_level = ref_arr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits