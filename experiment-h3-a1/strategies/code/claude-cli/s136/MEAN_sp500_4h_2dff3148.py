import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 300, "int"),
    "ma_n": (10, 60, "int"),
    "k_atr": (0.5, 3.5, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, ma_n, k_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_mid = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    lower_band = sma_mid - k_atr * atr

    regime_on = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_mid"] = sma_mid
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["regime_on"] = regime_on
    return out


def generate_signals(df, trend_n, ma_n, k_atr, atr_n, hold_max):
    ind = indicators(df, trend_n, ma_n, k_atr, atr_n, hold_max)
    close = df["close"]

    regime_on = ind["regime_on"].fillna(False)
    below_band = close < ind["lower_band"]

    raw_entry = (regime_on & below_band).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ma_ref = np.nan

    n = len(df)
    close_vals = close.values
    sma_mid_vals = ind["sma_mid"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_ma_ref = sma_mid_vals[i]
        else:
            bars_held = i - entry_idx
            recovered_ma = (
                not np.isnan(sma_mid_vals[i]) and close_vals[i] > sma_mid_vals[i]
            )
            time_stop = bars_held >= hold_max

            if recovered_ma or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ma_ref = np.nan

    return entries, exits