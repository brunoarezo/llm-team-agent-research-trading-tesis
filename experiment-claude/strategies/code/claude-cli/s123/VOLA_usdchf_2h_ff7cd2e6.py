import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.2, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "cierre_max": (0.1, 0.6, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, exp_mult, atr_n, cierre_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rango = high - low
    mid = (high + low) / 2.0
    dist_centro = (close - mid).abs()

    rango_prev = rango.shift(1)
    atr_prev = atr.shift(1)
    dist_centro_prev = dist_centro.shift(1)
    close_prev = close.shift(1)
    open_prev = open_.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["mid"] = mid
    out["dist_centro"] = dist_centro
    out["rango_prev"] = rango_prev
    out["atr_prev"] = atr_prev
    out["dist_centro_prev"] = dist_centro_prev
    out["ratio_expansion"] = rango_prev / atr_prev
    out["desplazamiento_bajista_prev"] = open_prev - close_prev
    return out


def generate_signals(df, exp_mult, atr_n, cierre_max, hold_bars):
    ind = indicators(df, exp_mult, atr_n, cierre_max, hold_bars)

    rango_prev = ind["rango_prev"]
    atr_prev = ind["atr_prev"]
    dist_centro_prev = ind["dist_centro_prev"]
    desplazamiento_bajista_prev = ind["desplazamiento_bajista_prev"]

    cond_expansion = rango_prev > exp_mult * atr_prev
    cond_center = dist_centro_prev < 0.17 * rango_prev
    cond_close_limit = desplazamiento_bajista_prev < cierre_max * rango_prev

    raw_entry = (cond_expansion & cond_center & cond_close_limit).fillna(False)

    rango_actual = ind["rango"]
    atr_actual = ind["atr"]
    cond_exit_vol = (rango_actual < atr_actual).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    cond_exit_vol_arr = cond_exit_vol.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if cond_exit_vol_arr[i] or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits