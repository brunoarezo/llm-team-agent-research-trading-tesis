import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_window": (150, 450, "int"),
    "atr_window": (20, 100, "int"),
    "k_entry": (0.8, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, trend_window, atr_window, k_entry, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    bar_return = close.pct_change()
    ret_over_atr = bar_return / (atr / close)

    vol_ma = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["ret_over_atr"] = ret_over_atr
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, trend_window, atr_window, k_entry, vol_mult, hold_max):
    ind = indicators(df, trend_window, atr_window, k_entry, vol_mult, hold_max)
    close = df["close"]
    high = df["high"]

    uptrend = close > ind["sma_trend"]
    plunge = ind["ret_over_atr"] < -k_entry
    heavy_vol = ind["vol_ratio"] > vol_mult

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["vol_ma"].notna()

    entry_signal = uptrend & plunge & heavy_vol & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high.iloc[i]
        else:
            bars_held = i - entry_idx
            if close.iloc[i] > entry_bar_high or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan

    return entries, exits