import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.3, 2.5, "float"),
    "vol_mult": (1.1, 2.2, "float"),
    "tail_max": (0.2, 0.5, "float"),
    "hold_max": (2, 10, "int"),
    "atr_stop_mult": (0.2, 1.0, "float"),
}


def indicators(df, range_mult, vol_mult, tail_max, hold_max, atr_stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    sma_rng20 = rng.rolling(20).mean()
    sma_vol20 = volume.rolling(20).mean()

    # close location within range (0 = at low, 1 = at high)
    close_loc = (close - low) / rng.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # barra t-1 (la barra de desplome), referenciada desde t usando shift(1)
    rng_t1 = rng.shift(1)
    sma_rng20_t1 = sma_rng20.shift(1)
    open_t1 = open_.shift(1)
    close_t1 = close.shift(1)
    low_t1 = low.shift(1)
    high_t1 = high.shift(1)
    close_loc_t1 = close_loc.shift(1)
    vol_t1 = volume.shift(1)

    # barra t-2 (el pico de actividad), referenciada desde t usando shift(2)
    vol_t2 = volume.shift(2)
    sma_vol20_t2 = sma_vol20.shift(2)

    atr14_t1 = atr14.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rng_t1"] = rng_t1
    out["sma_rng20_t1"] = sma_rng20_t1
    out["rng_ratio_t1"] = rng_t1 / sma_rng20_t1.replace(0, np.nan)
    out["bearish_t1"] = (close_t1 < open_t1).astype(float)
    out["close_loc_t1"] = close_loc_t1
    out["vol_t1"] = vol_t1
    out["vol_t2"] = vol_t2
    out["sma_vol20_t2"] = sma_vol20_t2
    out["vol_ratio_t2"] = vol_t2 / sma_vol20_t2.replace(0, np.nan)
    out["vol_decaying"] = (vol_t1 < vol_t2).astype(float)
    out["low_t1"] = low_t1
    out["high_t1"] = high_t1
    out["atr14_t1"] = atr14_t1
    out["stop_level"] = low_t1 - atr_stop_mult * atr14_t1
    out["target_level"] = high_t1

    return out


def generate_signals(df, range_mult, vol_mult, tail_max, hold_max, atr_stop_mult):
    ind = indicators(df, range_mult, vol_mult, tail_max, hold_max, atr_stop_mult)
    close = df["close"]
    n = len(df)

    rng_ok = ind["rng_t1"] > range_mult * ind["sma_rng20_t1"]
    bearish_ok = ind["bearish_t1"] > 0.5
    tail_ok = ind["close_loc_t1"] < tail_max
    vol_spike_ok = ind["vol_t2"] > vol_mult * ind["sma_vol20_t2"]
    vol_decay_ok = ind["vol_decaying"] > 0.5

    valid = (
        ind["rng_t1"].notna()
        & ind["sma_rng20_t1"].notna()
        & ind["vol_t2"].notna()
        & ind["sma_vol20_t2"].notna()
        & ind["atr14_t1"].notna()
    )

    entries = (
        rng_ok & bearish_ok & tail_ok & vol_spike_ok & vol_decay_ok & valid
    ).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    target_arr = ind["target_level"].to_numpy(dtype=float)
    stop_arr = ind["stop_level"].to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    bars_held = 0
    target_lvl = np.nan
    stop_lvl = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close_arr[i] >= target_lvl
            hit_stop = close_arr[i] < stop_lvl
            time_out = bars_held >= hold_max
            if hit_target or hit_stop or time_out:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            bars_held = 0
            target_lvl = target_arr[i]
            stop_lvl = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits