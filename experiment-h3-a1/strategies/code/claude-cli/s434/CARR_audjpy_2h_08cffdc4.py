import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "band_mult": (0.5, 3.0, "float"),
    "vol_decay": (0.3, 0.95, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, lookback, band_mult, vol_decay, hold_bars):
    close = df["close"]

    sma = close.rolling(lookback, min_periods=lookback).mean()

    returns = close.pct_change()
    ret_std = returns.rolling(lookback, min_periods=lookback).std()
    band = band_mult * ret_std * close
    lower_band = sma - band

    realized_vol = returns.rolling(6, min_periods=6).std()
    rolling_peak_vol = realized_vol.rolling(lookback, min_periods=lookback).max()
    vol_threshold = vol_decay * rolling_peak_vol

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["lower_band"] = lower_band
    out["realized_vol"] = realized_vol
    out["rolling_peak_vol"] = rolling_peak_vol
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, lookback, band_mult, vol_decay, hold_bars):
    close = df["close"]
    ind = indicators(df, lookback, band_mult, vol_decay, hold_bars)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    realized_vol = ind["realized_vol"]
    vol_threshold = ind["vol_threshold"]

    below_band = close < lower_band
    vol_deflated = realized_vol < vol_threshold

    entry_cond = (below_band & vol_deflated).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_vals = entry_cond.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            recovered = (not math.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits