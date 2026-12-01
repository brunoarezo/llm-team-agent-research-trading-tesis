import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_slow": (8, 72, "int"),
    "w_fast": (4, 36, "int"),
    "vr_max": (0.40, 1.00, "float"),
    "hold_max": (3, 24, "int"),
}


def indicators(df, n_slow, w_fast, vr_max, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_s = log_ret.rolling(window=w_fast, min_periods=w_fast).std()
    rv_l = log_ret.rolling(window=4 * w_fast, min_periods=4 * w_fast).std()
    vr = rv_s / rv_l

    mom = np.log(close / close.shift(n_slow))

    hour = pd.Series(df.index.hour, index=df.index)
    operable = (hour != 0)

    out = pd.DataFrame(index=df.index)
    out["rv_s"] = rv_s
    out["rv_l"] = rv_l
    out["vr"] = vr
    out["mom"] = mom
    out["operable"] = operable
    return out


def generate_signals(df, n_slow, w_fast, vr_max, hold_max):
    ind = indicators(df, n_slow, w_fast, vr_max, hold_max)
    vr = ind["vr"]
    mom = ind["mom"]
    operable = ind["operable"]

    # (a) tendencia de avance; (b) contraccion de varianza
    cond = (mom > 0) & (vr <= vr_max)
    cond = cond.fillna(False)

    # arranque de episodio: condicion verdadera ahora y falsa en las 6 barras anteriores
    prev6_any = cond.shift(1).rolling(window=6, min_periods=6).max()
    start_episode = cond & (prev6_any == 0)
    start_episode = start_episode.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    exit_const = 1.25  # umbral fijo de expansion de varianza para la salida

    cond_arr = start_episode.values
    operable_arr = operable.values
    vr_arr = vr.values
    mom_arr = mom.values

    in_position = False
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if operable_arr[i] and cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            if operable_arr[i]:
                bars_held = i - entry_pos
                vr_i = vr_arr[i]
                mom_i = mom_arr[i]

                hit_time = bars_held >= hold_max
                hit_vr = (not np.isnan(vr_i)) and (vr_i > exit_const)
                hit_mom = (not np.isnan(mom_i)) and (mom_i < 0)

                if hit_time or hit_vr or hit_mom:
                    exits.iloc[i] = True
                    in_position = False
                    entry_pos = -1

    return entries, exits