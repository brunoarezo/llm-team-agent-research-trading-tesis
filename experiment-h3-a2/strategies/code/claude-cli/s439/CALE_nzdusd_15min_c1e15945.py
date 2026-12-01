import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (2, 24, "int"),
    "prior_ret_thr": (-0.8, 0.1, "float"),
    "lookback_prior": (8, 48, "int"),
}


def indicators(df, entry_hour, hold_bars, prior_ret_thr, lookback_prior):
    close = df["close"]

    # Retorno porcentual acumulado durante las lookback_prior barras previas,
    # calculado solo con datos ya cerrados (shift(1) para evitar la barra actual).
    prior_ret = close.shift(1).pct_change(periods=lookback_prior) * 100.0

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    is_weekday = pd.Series(df.index.dayofweek < 5, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["prior_ret"] = prior_ret
    out["is_entry_hour"] = is_entry_hour
    out["is_weekday"] = is_weekday
    return out


def generate_signals(df, entry_hour, hold_bars, prior_ret_thr, lookback_prior):
    ind = indicators(df, entry_hour, hold_bars, prior_ret_thr, lookback_prior)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day = df.index.normalize()

    candidate = (
        ind["is_entry_hour"]
        & ind["is_weekday"]
        & (ind["prior_ret"] < prior_ret_thr)
        & ind["prior_ret"].notna()
    )

    # Garantiza una sola entrada por día: toma la primera barra válida de cada día.
    entered_days = set()
    cand_idx = np.flatnonzero(candidate.to_numpy())

    for i in cand_idx:
        d = day[i]
        if d in entered_days:
            continue
        entered_days.add(d)
        entries.iloc[i] = True
        exit_i = i + hold_bars
        if exit_i < n:
            exits.iloc[exit_i] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits