import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (30, 250, "int"),
    "band_atr": (0.5, 3.0, "float"),
    "atr_window": (10, 80, "int"),
    "hold_bars": (5, 60, "int"),
}


def _atr(df, atr_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_window, min_periods=atr_window).mean()


def indicators(df, ma_len, band_atr, atr_window, hold_bars):
    sma = df["close"].rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_window)
    lower_band = sma - band_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["dist_to_sma"] = df["close"] - sma
    return out


def generate_signals(df, ma_len, band_atr, atr_window, hold_bars):
    sma = df["close"].rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_window)
    lower_band = sma - band_atr * atr

    close = df["close"]
    valid = sma.notna() & atr.notna()

    raw_entry = valid & (close < lower_band)
    raw_exit_sma = valid & (close >= sma)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_sma_vals = raw_exit_sma.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_sma_vals[i] or bars_in_position >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits