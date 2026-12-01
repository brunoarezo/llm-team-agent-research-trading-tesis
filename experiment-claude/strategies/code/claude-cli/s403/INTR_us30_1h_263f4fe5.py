import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "vent_previa": (2, 6, "int"),
    "k_debil": (0.3, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, vent_previa, k_debil, hold_bars):
    close = df["close"]

    ret_prev = close.pct_change(vent_previa)
    rolling_std = ret_prev.rolling(100, min_periods=20).std()

    ret_prev_shift = ret_prev.shift(1)
    rolling_std_shift = rolling_std.shift(1)

    threshold = -k_debil * rolling_std_shift

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["ret_prev_shift"] = ret_prev_shift
    out["rolling_std_shift"] = rolling_std_shift
    out["threshold"] = threshold
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, vent_previa, k_debil, hold_bars):
    ind = indicators(df, hora_entrada, vent_previa, k_debil, hold_bars)

    hora_match = ind["hora"] == hora_entrada
    tramo_debil = (ind["ret_prev_shift"] < 0) & (
        ind["ret_prev_shift"] < ind["threshold"]
    )

    entries = (hora_match & tramo_debil).fillna(False)

    n = len(df)
    exit_idx = np.full(n, -1, dtype=int)
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = 1

    exits = pd.Series(exit_idx == 1, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits