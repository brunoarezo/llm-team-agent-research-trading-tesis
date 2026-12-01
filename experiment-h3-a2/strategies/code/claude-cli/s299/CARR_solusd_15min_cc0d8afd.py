import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k": (0.8, 2.5, "float"),
    "vol_mult": (1.3, 4.0, "float"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, atr_n, k, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = (close - open_) / open_
    threshold = -k * (atr / close)

    vol_median = volume.rolling(atr_n, min_periods=atr_n).median().shift(1)
    vol_ratio = volume / vol_median

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    is_crash = (bar_return < threshold) & (vol_ratio > vol_mult) & (close_pos < (1.0 / 3.0))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["threshold"] = threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["is_crash"] = is_crash.astype(float)
    return out


def generate_signals(df, atr_n, k, vol_mult, hold_max):
    ind = indicators(df, atr_n, k, vol_mult, hold_max)
    is_crash = ind["is_crash"].fillna(0).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Entrada en la apertura de la barra siguiente a la barra de cascada
    entry_signal = is_crash.shift(1).fillna(False)

    close = df["close"].values
    crash_open = df["open"].values
    crash_low = df["low"].values

    in_position = False
    bars_held = 0
    ref_open = np.nan
    ref_low = np.nan

    entry_arr = entry_signal.values
    exit_arr = np.zeros(n, dtype=bool)
    entries_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                # la barra de cascada es la anterior (i-1)
                in_position = True
                bars_held = 0
                ref_open = crash_open[i - 1]
                ref_low = crash_low[i - 1]
                entries_arr[i] = True
        else:
            bars_held += 1
            c = close[i]
            cond_a = c > ref_open
            cond_b = bars_held >= hold_max
            cond_c = c < ref_low
            if cond_a or cond_b or cond_c:
                exit_arr[i] = True
                in_position = False
                bars_held = 0
                ref_open = np.nan
                ref_low = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits