import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "band_k": (0.5, 4.0, "float"),
    "regime_n": (50, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, atr_n, band_k, regime_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    sma_ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sma_regime = close.rolling(window=regime_n, min_periods=regime_n).mean()
    lower_band = sma_ma - band_k * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["sma_ma"] = sma_ma
    out["sma_regime"] = sma_regime
    out["lower_band"] = lower_band
    return out


def generate_signals(df, ma_n, atr_n, band_k, regime_n, hold_max):
    ind = indicators(df, ma_n, atr_n, band_k, regime_n, hold_max)
    close = df["close"]

    sma_ma = ind["sma_ma"]
    sma_regime = ind["sma_regime"]
    lower_band = ind["lower_band"]

    valid = sma_ma.notna() & sma_regime.notna() & lower_band.notna()
    raw_entry = valid & (close < lower_band) & (close > sma_regime)

    n = len(df)
    close_vals = close.to_numpy(copy=True)
    sma_ma_vals = sma_ma.to_numpy(copy=True)
    raw_entry_vals = raw_entry.to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reverted = (not np.isnan(sma_ma_vals[i])) and close_vals[i] >= sma_ma_vals[i]
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits