import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "n_prev": (2, 12, "int"),
    "hold_bars": (2, 12, "int"),
    "min_disp_pips": (0.0, 30.0, "float"),
}

_PIP_SIZE = 0.0001


def indicators(df, dow_entry, n_prev, hold_bars, min_disp_pips):
    close = df["close"]

    prev_return = close.pct_change(n_prev)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = (dow == int(round(dow_entry))).astype(int)

    first_bar_of_day = (dow != dow.shift(1)).astype(int)

    displacement_pips = (prev_return.abs() * close) / _PIP_SIZE

    out = pd.DataFrame(index=df.index)
    out["prev_return"] = prev_return
    out["dow"] = dow
    out["is_target_dow"] = is_target_dow
    out["first_bar_of_day"] = first_bar_of_day
    out["displacement_pips"] = displacement_pips
    return out


def generate_signals(df, dow_entry, n_prev, hold_bars, min_disp_pips):
    ind = indicators(df, dow_entry, n_prev, hold_bars, min_disp_pips)

    is_entry_bar = (ind["is_target_dow"] == 1) & (ind["first_bar_of_day"] == 1)
    weak_prior = ind["prev_return"] < 0
    enough_displacement = ind["displacement_pips"] >= min_disp_pips

    entries = (is_entry_bar & weak_prior & enough_displacement).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    hold = int(round(hold_bars))
    for i in entry_idx:
        exit_pos = i + hold
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits