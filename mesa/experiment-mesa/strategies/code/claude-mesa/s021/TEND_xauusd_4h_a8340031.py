import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "t_thr": (0.5, 2.0, "float"),
    "hold_mult": (0.5, 2.0, "float"),
    "atr_n": (10, 50, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, n, t_thr, hold_mult, atr_n):
    close = df["close"]

    mom = close / close.shift(n) - 1.0
    atr = _atr(df, atr_n)
    scale = atr / close
    norm_mom = mom / scale

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr"] = atr
    out["scale"] = scale
    out["norm_mom"] = norm_mom
    out["t_thr"] = t_thr
    out["hold_mult"] = hold_mult
    return out


def generate_signals(df, n, t_thr, hold_mult, atr_n):
    close = df["close"]
    ind = indicators(df, n, t_thr, hold_mult, atr_n)
    norm_mom = ind["norm_mom"]

    cond = norm_mom >= t_thr
    cond_prev = cond.shift(1).fillna(False)
    cross_up = cond & (~cond_prev)

    # hora de broker: no operar en la barra de las 00:00
    not_midnight = df.index.hour != 0

    mom_now = close / close.shift(n) - 1.0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_hold = int(round(hold_mult * n))
    if max_hold < 1:
        max_hold = 1

    in_position = False
    entry_idx = -1

    valid_entry = cross_up & not_midnight & cond.notna()

    idx = df.index
    n_bars = len(idx)

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            mom_val = mom_now.iloc[i]
            mom_exit = (not pd.isna(mom_val)) and (mom_val <= 0.0)
            time_exit = bars_held >= max_hold
            if mom_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        else:
            if bool(valid_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits