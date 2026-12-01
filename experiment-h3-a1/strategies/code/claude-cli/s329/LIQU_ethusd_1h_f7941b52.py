import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "caida_atr": (1.0, 3.5, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, caida_atr, vol_mult, hold_max):
    atr_prev = _atr(df, atr_len).shift(1)
    ret = df["close"] - df["close"].shift(1)
    vol_avg_prev = df["volume"].rolling(atr_len, min_periods=atr_len).mean().shift(1)
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng

    caida_umbral = caida_atr * atr_prev
    vol_umbral = vol_mult * vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["ret"] = ret
    out["caida_umbral"] = caida_umbral
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_umbral"] = vol_umbral
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_len, caida_atr, vol_mult, hold_max):
    ind = indicators(df, atr_len, caida_atr, vol_mult, hold_max)

    cond_caida = (ind["ret"] < 0) & (ind["ret"].abs() > ind["caida_umbral"])
    cond_volumen = df["volume"] > ind["vol_umbral"]
    cond_capitulacion = ind["close_pos"] < (1.0 / 3.0)

    valid = ind["atr_prev"].notna() & ind["vol_avg_prev"].notna() & ind["close_pos"].notna()

    signal_bar = cond_caida & cond_volumen & cond_capitulacion & valid

    entries = signal_bar.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for idx in entry_idx:
        entry_high = high_vals[idx]
        exit_pos = None
        limit = min(idx + hold_max, n - 1)
        for j in range(idx + 1, limit + 1):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits