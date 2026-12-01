import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rng_mult": (1.3, 3.5, "float"),
    "rec_min": (0.4, 0.8, "float"),
    "tic_mult": (0.8, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, rng_mult, rec_min, tic_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media de rango verdadero de las atr_n barras PREVIAS (excluye la actual)
    atr_avg = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    # Media de volumen de tics de las atr_n barras PREVIAS (excluye la actual)
    vol_avg = volume.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    range_ratio = rng / atr_avg
    recovery = (close - low) / rng.replace(0, np.nan)
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr_avg"] = atr_avg
    out["range_ratio"] = range_ratio
    out["recovery"] = recovery
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, atr_n, rng_mult, rec_min, tic_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, rng_mult, rec_min, tic_mult, hold_bars)

    is_excep_range = ind["range_ratio"] > rng_mult
    is_recovered = ind["recovery"] > rec_min
    is_high_vol = ind["vol_ratio"] > tic_mult

    entry_signal = is_excep_range & is_recovered & is_high_vol
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan
    entry_low = np.nan

    idx = df.index
    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            time_up = bars_in_trade >= hold_bars

            if hit_target or hit_stop or time_up:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_in_trade = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                entry_high = high_arr[i]
                entry_low = low_arr[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits