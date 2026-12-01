import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (4, 16, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (1.5, 4.0, "float"),
    "vol_mult": (1.3, 4.0, "float"),
    "rebote_frac": (0.1, 0.6, "float"),
}

STOP_PCT = 0.06
HOLD_BARS = 16


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, n_look, atr_n, k_atr, vol_mult, rebote_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_n)

    caida = (close - close.shift(n_look)) / atr.replace(0, np.nan)

    vol_median = volume.rolling(96, min_periods=96).median()
    vol_ratio = volume / vol_median.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    rebote_pos = (close - low) / rng

    sma = close.rolling(n_look, min_periods=n_look).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["vol_ratio"] = vol_ratio
    out["rebote_pos"] = rebote_pos
    out["sma"] = sma
    return out


def generate_signals(df, n_look, atr_n, k_atr, vol_mult, rebote_frac):
    ind = indicators(df, n_look, atr_n, k_atr, vol_mult, rebote_frac)
    close = df["close"]

    caida = ind["caida"]
    vol_ratio = ind["vol_ratio"]
    rebote_pos = ind["rebote_pos"]
    sma = ind["sma"]

    cond_a = caida <= -k_atr
    cond_b = vol_ratio >= vol_mult
    cond_c = rebote_pos >= rebote_frac

    entry_signal = (cond_a & cond_b & cond_c).fillna(False)

    entries = entry_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            ret = (close_arr[i] - entry_price) / entry_price if entry_price else 0.0
            sma_val = sma_arr[i]
            cond_norm = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            cond_stop = ret <= -STOP_PCT
            cond_time = bars_in_pos >= HOLD_BARS
            if cond_norm or cond_stop or cond_time:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                bars_in_pos = 0
        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = close_arr[i]
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits