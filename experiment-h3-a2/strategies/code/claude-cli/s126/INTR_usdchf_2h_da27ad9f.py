import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hora_entrada": (0, 22, "int"),
    "n_conf": (2, 10, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, dia_semana, hora_entrada, n_conf, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    cum_return_n_conf = df["close"] / df["close"].shift(n_conf) - 1.0

    is_target_slot = ((dow == dia_semana) & (hour <= hora_entrada)).astype(int)

    return pd.DataFrame(
        {
            "day_of_week": dow,
            "hour": hour,
            "cum_return_n_conf": cum_return_n_conf,
            "is_target_slot": is_target_slot,
        },
        index=idx,
    )


def generate_signals(df, dia_semana, hora_entrada, n_conf, hold_bars):
    ind = indicators(df, dia_semana, hora_entrada, n_conf, hold_bars)
    idx = df.index
    n = len(df)

    is_target_slot = ind["is_target_slot"].astype(bool)
    dates = idx.normalize()

    candidate = pd.Series(False, index=idx)
    flag_df = pd.DataFrame({"date": dates, "is_target": is_target_slot.values}, index=idx)
    for _, group in flag_df.groupby("date"):
        true_idx = group.index[group["is_target"]]
        if len(true_idx) > 0:
            candidate.loc[true_idx[-1]] = True

    confirm = ind["cum_return_n_conf"] < 0.0
    confirm = confirm.fillna(False)

    entries = (candidate & confirm).fillna(False)

    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits