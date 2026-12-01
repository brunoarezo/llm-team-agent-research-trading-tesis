import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_len": (20, 45, "int"),
    "disloc_atr": (1.0, 3.5, "float"),
    "hold_max": (6, 30, "int"),
}


def indicators(df, anchor_len, disloc_atr, hold_max):
    # Subserie de barras utiles: hora de broker distinta de 00:00
    hour = df.index.hour
    mask = hour != 0
    sub_close = df["close"][mask]
    sub_high = df["high"][mask]
    sub_low = df["low"][mask]

    prev_close = sub_close.shift(1)
    tr1 = sub_high - sub_low
    tr2 = (sub_high - prev_close).abs()
    tr3 = (sub_low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()
    atr_prev = atr.shift(1)

    anchor = sub_close.rolling(anchor_len, min_periods=anchor_len).mean()
    roll_min10 = sub_close.rolling(10, min_periods=10).min()
    dislocation_level = anchor - disloc_atr * atr_prev

    out = pd.DataFrame(index=df.index)
    out["close_util"] = sub_close.reindex(df.index)
    out["anchor"] = anchor.reindex(df.index)
    out["atr"] = atr.reindex(df.index)
    out["atr_prev"] = atr_prev.reindex(df.index)
    out["roll_min10"] = roll_min10.reindex(df.index)
    out["dislocation_level"] = dislocation_level.reindex(df.index)
    return out


def generate_signals(df, anchor_len, disloc_atr, hold_max):
    ind = indicators(df, anchor_len, disloc_atr, hold_max)

    hour = df.index.hour
    mask = hour != 0
    util_index = df.index[mask]

    close_u = ind["close_util"].loc[util_index]
    anchor_u = ind["anchor"].loc[util_index]
    atr_u = ind["atr"].loc[util_index]
    atr_prev_u = ind["atr_prev"].loc[util_index]
    roll_min10_u = ind["roll_min10"].loc[util_index]
    disloc_u = ind["dislocation_level"].loc[util_index]

    entries_full = pd.Series(False, index=df.index)
    exits_full = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    fixed_atr = None  # A: ATR(20) evaluado una barra antes de la entrada, fijo
    bars_held = 0

    n = len(util_index)
    for i in range(n):
        ts = util_index[i]

        c = close_u.iloc[i]
        anc = anchor_u.iloc[i]

        if np.isnan(c) or np.isnan(anc):
            continue

        if not in_position:
            dlevel = disloc_u.iloc[i]
            rmin = roll_min10_u.iloc[i]
            ap = atr_prev_u.iloc[i]

            if np.isnan(dlevel) or np.isnan(rmin) or np.isnan(ap):
                continue

            cond_disloc = c <= dlevel
            cond_min10 = c <= rmin

            if cond_disloc and cond_min10:
                entries_full.loc[ts] = True
                in_position = True
                entry_price = c
                fixed_atr = atr_u.iloc[i - 1] if i - 1 >= 0 else np.nan
                bars_held = 0
        else:
            bars_held += 1

            exit_now = False

            if not np.isnan(anc) and c >= anc:
                exit_now = True

            if not exit_now and fixed_atr is not None and not np.isnan(fixed_atr):
                stop_level = entry_price - 2.0 * fixed_atr
                if c <= stop_level:
                    exit_now = True

            if not exit_now and bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_full.loc[ts] = True
                in_position = False
                entry_price = None
                fixed_atr = None
                bars_held = 0

    return entries_full, exits_full