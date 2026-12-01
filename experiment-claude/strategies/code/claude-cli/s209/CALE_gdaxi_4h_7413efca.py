import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "ret_n": (3, 15, "int"),
    "entry_dow": (1, 3, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, trend_n, ret_n, entry_dow, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    ret_cum = close.pct_change(ret_n)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["ret_cum"] = ret_cum
    out["dow"] = dow
    out["above_trend"] = close > sma_trend
    out["weak_open"] = ret_cum < 0
    return out


def generate_signals(df, trend_n, ret_n, entry_dow, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, trend_n, ret_n, entry_dow, hold_bars)

    is_entry_dow = ind["dow"] == entry_dow
    signal_bar = is_entry_dow & ind["above_trend"] & ind["weak_open"]
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    signal_low = None

    signal_arr = signal_bar.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if not in_position:
            # una senal en la barra i-1 (cerrada) dispara entrada en apertura de la barra i
            if i > 0 and signal_arr[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                signal_low = low_arr[i - 1]
        else:
            bars_held = i - entry_idx
            stop_hit = close_arr[i] < signal_low
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                signal_low = None

    return entries, exits