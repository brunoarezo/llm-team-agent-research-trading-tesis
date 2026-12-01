import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_lookback": (20, 120, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, vol_lookback, vol_mult):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(vol_lookback, min_periods=vol_lookback).median()

    day = pd.Series(df.index.date, index=df.index)
    next_day = day.shift(-1)
    is_last_bar_of_day = (day != next_day) & next_day.notna()

    prev_day = day.shift(1)
    is_first_bar_of_day = (day != prev_day) & prev_day.notna()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_threshold"] = atr_median * vol_mult
    out["is_last_bar_of_day"] = is_last_bar_of_day
    out["is_first_bar_of_day"] = is_first_bar_of_day
    return out


def generate_signals(df, atr_n, vol_lookback, vol_mult):
    ind = indicators(df, atr_n, vol_lookback, vol_mult)

    low_vol_regime = ind["atr"] < ind["vol_threshold"]

    entries = ind["is_last_bar_of_day"] & low_vol_regime
    exits = ind["is_first_bar_of_day"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits