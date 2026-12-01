import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (16, 22, "int"),
    "atr_n": (3, 15, "int"),
    "mult_atr": (0.8, 2.5, "float"),
    "hold_bars": (1, 5, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_cierre, atr_n, mult_atr, hold_bars):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    tr = _true_range(df)
    atr_short = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_long = tr.rolling(window=5 * atr_n, min_periods=5 * atr_n).mean()
    vol_ratio = atr_short / atr_long

    is_friday = pd.Series(dow == 4, index=idx)
    is_last_friday_bar = is_friday & (
        (pd.Series(dow, index=idx).shift(-1).fillna(-1) != 4)
    )
    # avoid shift(-1): compute "last friday bar of the day" using forward info is banned.
    # Instead, define entry bar as the friday bar whose close hour is the closing hour
    # of the trading day (<= hora_cierre and the next 2h step would exceed hora_cierre).
    is_last_friday_bar = is_friday & (hour <= hora_cierre) & (hour + 2 > hora_cierre)

    is_monday = pd.Series(dow == 0, index=idx)
    monday_group = is_monday.astype(int).groupby((~is_monday).cumsum())
    bar_in_monday_run = idx.to_series().groupby(
        (~is_monday).cumsum()
    ).cumcount() + 1
    bar_in_monday_run = pd.Series(bar_in_monday_run.values, index=idx)
    bar_in_monday_run = bar_in_monday_run.where(is_monday, 0)

    ind = pd.DataFrame(index=idx)
    ind["vol_ratio"] = vol_ratio
    ind["is_entry_bar"] = is_last_friday_bar
    ind["is_monday"] = is_monday
    ind["bar_in_monday_run"] = bar_in_monday_run
    return ind


def generate_signals(df, hora_cierre, atr_n, mult_atr, hold_bars):
    ind = indicators(df, hora_cierre, atr_n, mult_atr, hold_bars)

    calm_week = ind["vol_ratio"] <= mult_atr
    calm_week = calm_week.fillna(False)

    entries = ind["is_entry_bar"] & calm_week

    exits = ind["is_monday"] & (ind["bar_in_monday_run"] == hold_bars)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits