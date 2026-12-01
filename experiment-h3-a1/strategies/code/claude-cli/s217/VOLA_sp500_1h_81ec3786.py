import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "ext_min": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_n, atr_n, ext_min, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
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
    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    extension = (sma - close) / atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["sma"] = sma
    out["extension"] = extension
    return out


def generate_signals(df, ma_n, atr_n, ext_min, hold_bars, stop_atr):
    ind = indicators(df, ma_n, atr_n, ext_min, hold_bars, stop_atr)
    sma = ind["sma"]
    atr = ind["atr"]
    extension = ind["extension"]

    close = df["close"]
    low = df["low"]
    n = len(df)

    ext_prev = extension.shift(1)
    low_prev = low.shift(1)

    cond_extension = ext_prev >= ext_min
    cond_exhaustion = low >= low_prev
    raw_entry = (cond_extension & cond_exhaustion).fillna(False)

    exit_sma_cross = (close >= sma).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values
    exit_sma_vals = exit_sma_cross.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_hit = close_vals[i] < (entry_price - stop_atr * entry_atr)

            do_exit = bool(exit_sma_vals[i]) or (bars_held >= hold_bars) or stop_hit

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits