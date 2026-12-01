import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_actividad": (24, 300, "int"),
    "umbral_tics": (0.3, 0.8, "float"),
    "tendencia_len": (50, 500, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, vent_actividad, umbral_tics, tendencia_len, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    activity_median = volume.rolling(vent_actividad, min_periods=vent_actividad).median()
    activity_ratio = volume / activity_median

    bar_return = (close - open_) / open_

    trend_ma = close.rolling(tendencia_len, min_periods=tendencia_len).mean()
    above_trend = close - trend_ma

    out = pd.DataFrame(index=df.index)
    out["activity_ratio"] = activity_ratio
    out["bar_return"] = bar_return
    out["trend_ma"] = trend_ma
    out["above_trend"] = above_trend
    return out


def generate_signals(df, vent_actividad, umbral_tics, tendencia_len, hold_bars):
    ind = indicators(df, vent_actividad, umbral_tics, tendencia_len, hold_bars)

    low_activity = ind["activity_ratio"] < umbral_tics
    negative_bar = ind["bar_return"] < 0
    uptrend = ind["above_trend"] > 0

    entries = (low_activity & negative_bar & uptrend).fillna(False)

    entry_open = df["open"].where(entries)
    entry_open_ffill = entry_open.ffill()

    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = pd.Series(np.arange(len(df)), index=df.index).where(entries).ffill()
    bar_idx = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_idx - last_entry_idx

    close_above_entry_open = df["close"] > entry_open_ffill
    time_exit = bars_since_entry >= hold_bars

    exits = (close_above_entry_open | time_exit).fillna(False)
    exits = exits & last_entry_idx.notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits