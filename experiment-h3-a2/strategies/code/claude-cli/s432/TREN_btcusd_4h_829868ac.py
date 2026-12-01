import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_bars": (10, 50, "int"),
    "exp_rango": (1.0, 2.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, canal_bars, exp_rango, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    atr = tr.rolling(canal_bars).mean()

    canal_max_prev = close.shift(1).rolling(canal_bars).max()

    vol_media_prev = volume.shift(1).rolling(canal_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["canal_max_prev"] = canal_max_prev
    out["vol_media_prev"] = vol_media_prev
    out["ratio_rango"] = tr / atr
    out["ratio_vol"] = volume / vol_media_prev
    out["ruptura"] = close - canal_max_prev
    return out


def generate_signals(df, canal_bars, exp_rango, vol_mult, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, canal_bars, exp_rango, vol_mult, hold_bars)

    cond_ruptura = close > ind["canal_max_prev"]
    cond_expansion = ind["true_range"] > (exp_rango * ind["atr"])
    cond_volumen = df["volume"] > (vol_mult * ind["vol_media_prev"])

    raw_entry = cond_ruptura & cond_expansion & cond_volumen
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close_arr[i] < entry_low
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]

    if in_position and n > 0:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s