import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_barras": (4, 24, "int"),
    "atr_n": (10, 40, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_max": (12, 96, "int"),
    "vol_lookback": (12, 48, "int"),
}


def indicators(df, caida_barras, atr_n, k, hold_max, vol_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret_n = close / close.shift(caida_barras) - 1
    atr_frac = atr / close
    umbral_caida = -k * atr_frac

    vol_prev = volume.shift(1)
    vol_median_24 = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).median()

    max_prev_n = high.shift(1).rolling(caida_barras, min_periods=caida_barras).max()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["umbral_caida"] = umbral_caida
    out["volume"] = volume
    out["vol_prev"] = vol_prev
    out["vol_median_24"] = vol_median_24
    out["max_prev_n"] = max_prev_n
    return out


def generate_signals(df, caida_barras, atr_n, k, hold_max, vol_lookback):
    ind = indicators(df, caida_barras, atr_n, k, hold_max, vol_lookback)
    close = df["close"]

    caida_severa = ind["ret_n"] < ind["umbral_caida"]
    agotamiento_tics = (ind["volume"] < ind["vol_prev"]) & (
        ind["volume"] < ind["vol_median_24"]
    )

    valid = (
        ind["ret_n"].notna()
        & ind["umbral_caida"].notna()
        & ind["vol_prev"].notna()
        & ind["vol_median_24"].notna()
        & ind["max_prev_n"].notna()
    )

    entry_signal = caida_severa & agotamiento_tics & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    entry_signal_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    max_prev_n_arr = ind["max_prev_n"].to_numpy()

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                recovery_level = max_prev_n_arr[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(recovery_level)) and (close_arr[i] > recovery_level)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    return entries, exits