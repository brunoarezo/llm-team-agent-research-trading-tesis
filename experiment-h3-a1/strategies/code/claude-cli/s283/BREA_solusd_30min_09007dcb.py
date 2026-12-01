import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "don_exit": (5, 30, "int"),
    "atr_mult": (1.5, 6.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, don_n, vol_mult, don_exit, atr_mult, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(don_n).max()
    donchian_low_exit = close.shift(1).rolling(don_exit).min()

    vol_avg = volume.rolling(100).mean()
    vol_ratio = volume / vol_avg

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, don_n, vol_mult, don_exit, atr_mult, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(don_n).max()
    donchian_low_exit = close.shift(1).rolling(don_exit).min()

    vol_avg = volume.rolling(100).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    entries = (close > donchian_high) & (volume > vol_mult * vol_avg)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    highest_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr.values
    donchian_low_exit_vals = donchian_low_exit.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                highest_since_entry = close_vals[i]
        else:
            highest_since_entry = max(highest_since_entry, close_vals[i])
            atr_i = atr_vals[i]
            trail_stop = (
                highest_since_entry - atr_mult * atr_i
                if not np.isnan(atr_i)
                else -np.inf
            )
            don_stop = donchian_low_exit_vals[i]
            stop_level = trail_stop
            if not np.isnan(don_stop):
                stop_level = max(stop_level, don_stop)

            if close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = np.nan

    return entries, exits