import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 120, "int"),
    "H_entry": (0, 5, "int"),
    "H_exit": (0, 5, "int"),
    "dow_entry": (0, 4, "int"),
    "dow_exit": (2, 6, "int"),
}


def indicators(df, N, H_entry, H_exit, dow_entry, dow_exit):
    sma = df["close"].rolling(window=N, min_periods=N).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)
    bar_hour_rank = dow.groupby(dow).cumcount() * 0  # placeholder, replaced below

    # Rango horario de la barra dentro del día (posición ordinal entre las
    # barras de 4h del mismo día), usado para localizar la barra "H_entry"
    # / "H_exit" del día sin mirar al futuro.
    day_key = df.index.normalize()
    bar_rank_in_day = pd.Series(range(len(df)), index=df.index)
    bar_rank_in_day = df.groupby(day_key).cumcount()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_minus_sma"] = df["close"] - sma
    out["dow"] = dow
    out["bar_rank_in_day"] = bar_rank_in_day
    return out


def generate_signals(df, N, H_entry, H_exit, dow_entry, dow_exit):
    ind = indicators(df, N, H_entry, H_exit, dow_entry, dow_exit)

    above_sma = df["close"] > ind["sma"]
    below_sma = df["close"] < ind["sma"]

    is_entry_slot = (ind["dow"] == dow_entry) & (ind["bar_rank_in_day"] == H_entry)
    is_exit_slot = (ind["dow"] == dow_exit) & (ind["bar_rank_in_day"] == H_exit)

    valid_sma = ind["sma"].notna()

    entries = is_entry_slot & above_sma & valid_sma
    exits = (is_exit_slot & valid_sma) | (below_sma & valid_sma)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits