import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_bars": (10, 60, "int"),
    "caida_atr": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_bars": (12, 120, "int"),
    "hold_max": (2, 30, "int"),
}


def indicators(df, atr_bars, caida_atr, vol_mult, vol_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()

    ret_norm = (close - open_) / atr.replace(0, np.nan)

    vol_avg = volume.rolling(window=vol_bars, min_periods=vol_bars).mean()
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_norm"] = ret_norm
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, atr_bars, caida_atr, vol_mult, vol_bars, hold_max):
    ind = indicators(df, atr_bars, caida_atr, vol_mult, vol_bars, hold_max)
    close = df["close"]
    low = df["low"]

    ret_norm_prev = ind["ret_norm"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)
    close_prev2 = close.shift(2)

    panic_bar = (ret_norm_prev < -caida_atr) & (vol_ratio_prev > vol_mult)

    reabsorcion = close > low_prev
    continua_subida = close > close_prev

    entries = panic_bar & reabsorcion & continua_subida
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low_prev = np.nan
    entry_close_prev2 = np.nan

    entries_arr = entries.values
    close_arr = close.values
    low_arr = low.values
    low_prev_arr = low_prev.values
    close_prev2_arr = close_prev2.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_recupera = (not np.isnan(entry_close_prev2)) and close_arr[i] >= entry_close_prev2
            cond_invalida = (not np.isnan(entry_low_prev)) and close_arr[i] < entry_low_prev
            cond_tiempo = bars_held >= hold_max

            if cond_recupera or cond_invalida or cond_tiempo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low_prev = np.nan
                entry_close_prev2 = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_low_prev = low_prev_arr[i]
            entry_close_prev2 = close_prev2_arr[i]

    return entries, exits