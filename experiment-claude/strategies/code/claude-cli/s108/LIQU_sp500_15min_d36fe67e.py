import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "tick_mult": (1.3, 3.5, "float"),
    "rango_mult": (0.6, 2.0, "float"),
    "close_pos_min": (0.5, 0.85, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, tick_mult, rango_mult, close_pos_min, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    vol_sma = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_sma_prev = vol_sma.shift(1)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    bar_return = close - open_
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    volume_ratio = volume / vol_sma_prev
    range_ratio = bar_range / atr_prev

    out = pd.DataFrame(index=df.index)
    out["vol_sma_prev"] = vol_sma_prev
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["volume_ratio"] = volume_ratio
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, vol_n, tick_mult, rango_mult, close_pos_min, hold_bars):
    ind = indicators(df, vol_n, tick_mult, rango_mult, close_pos_min, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_volume = ind["volume_ratio"] > tick_mult
    cond_return_neg = ind["bar_return"] < 0
    cond_range = ind["range_ratio"] > rango_mult
    cond_close_pos = ind["close_pos"] > close_pos_min

    entries = cond_volume & cond_return_neg & cond_range & cond_close_pos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()

    for i in entry_idx:
        signal_high = high_arr[i]
        signal_low = low_arr[i]
        max_exit = min(i + hold_bars, n - 1)
        exit_pos = max_exit  # salida por tiempo si no ocurre nada antes
        for j in range(i + 1, max_exit + 1):
            if close_arr[j] >= signal_high or close_arr[j] < signal_low:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits