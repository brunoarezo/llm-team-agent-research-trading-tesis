import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_lookback": (5, 30, "int"),
    "vol_pct": (20.0, 80.0, "float"),
}


def indicators(df, atr_lookback, vol_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_lookback, min_periods=atr_lookback).mean()
    vol_ratio = atr / close

    vol_rank = vol_ratio.rolling(250, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    dates = pd.Series(df.index.date, index=df.index)
    next_date = dates.shift(-1)
    is_last_bar_of_day = (dates != next_date) & next_date.notna()
    is_last_bar_of_day = is_last_bar_of_day.shift(1).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["vol_rank"] = vol_rank
    out["is_last_bar_of_day_prev"] = is_last_bar_of_day
    return out


def generate_signals(df, atr_lookback, vol_pct):
    ind = indicators(df, atr_lookback, vol_pct)

    dates = pd.Series(df.index.date, index=df.index)
    prev_date = dates.shift(1)
    is_first_bar_of_day = (dates != prev_date) & prev_date.notna()

    next_date = dates.shift(-1)
    is_last_bar_of_day = (dates != next_date) & next_date.notna()
    is_last_bar_of_day_now = is_last_bar_of_day.shift(1).fillna(False).astype(bool)

    low_vol_regime = ind["vol_rank"] < vol_pct

    entries = (is_last_bar_of_day_now & low_vol_regime).fillna(False).astype(bool)
    exits = is_first_bar_of_day.fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits