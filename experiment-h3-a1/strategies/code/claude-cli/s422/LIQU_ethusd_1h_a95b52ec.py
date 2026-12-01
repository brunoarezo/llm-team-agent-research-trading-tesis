import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_atr": (0.5, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_len": (10, 100, "int"),
    "rechazo": (0.5, 0.85, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, caida_atr, vol_mult, vol_len, rechazo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    close_prev = close.shift(1)
    prev_close_shift = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close_shift).abs()
    tr3 = (low - prev_close_shift).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    vol_avg = volume.rolling(vol_len, min_periods=vol_len).mean()

    rango = (high - low).replace(0, np.nan)

    caida_norm = (close_prev - low) / atr
    vol_ratio = volume / vol_avg
    rechazo_ratio = (close - low) / rango
    bajista_neta = close < close_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_norm"] = caida_norm
    out["vol_ratio"] = vol_ratio
    out["rechazo_ratio"] = rechazo_ratio
    out["bajista_neta"] = bajista_neta.astype(float)

    return out


def generate_signals(df, caida_atr, vol_mult, vol_len, rechazo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, caida_atr, vol_mult, vol_len, rechazo, hold_max)

    cond_caida = ind["caida_norm"] > caida_atr
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_rechazo = ind["rechazo_ratio"] > rechazo
    cond_bajista = ind["bajista_neta"] > 0.5

    entries_raw = cond_caida & cond_vol & cond_rechazo & cond_bajista
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
        else:
            bars_held = i - entry_idx
            exit_now = False
            if close_vals[i] > entry_high:
                exit_now = True
            elif close_vals[i] < entry_low:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan

    return entries, exits