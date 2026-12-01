import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 300, "int"),
    "pull_n": (10, 40, "int"),
    "band_mult": (0.5, 3.0, "float"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, trend_n, pull_n, band_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_pull = close.rolling(pull_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_pull = tr.rolling(pull_n).mean()

    lower_band = sma_pull - band_mult * atr_pull

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["atr_pull"] = atr_pull
    out["lower_band"] = lower_band
    return out


def generate_signals(df, trend_n, pull_n, band_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ind = indicators(df, trend_n, pull_n, band_mult, hold_max)
    sma_trend = ind["sma_trend"]
    sma_pull = ind["sma_pull"]
    lower_band = ind["lower_band"]

    regime = close > sma_trend
    retracement = close < close.shift(pull_n)
    touches_band = low <= lower_band
    turns_up = close > open_

    entries = (regime & retracement & touches_band & turns_up).fillna(False)

    recovered = close > sma_pull
    regime_broken = close < sma_trend

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    recovered_arr = recovered.fillna(False).to_numpy()
    regime_broken_arr = regime_broken.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if recovered_arr[i] or regime_broken_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits