import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_caida": (0.3, 1.6, "float"),
    "frac_cierre": (0.5, 0.85, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "k_target": (0.5, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}

_EPS = 1e-9


def indicators(df, k_caida, frac_cierre, vol_mult, k_target, hold_max):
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

    atr = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    rng = high - low
    close_pos = (close - low) / (rng + _EPS)

    vol_avg = volume.shift(1).rolling(20, min_periods=20).mean()

    drop = prev_close - close
    drop_threshold = k_caida * atr_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_pos"] = close_pos
    out["vol_avg"] = vol_avg
    out["drop"] = drop
    out["drop_threshold"] = drop_threshold
    out["target_mult"] = k_target
    out["hold_max"] = hold_max
    return out


def generate_signals(df, k_caida, frac_cierre, vol_mult, k_target, hold_max):
    ind = indicators(df, k_caida, frac_cierre, vol_mult, k_target, hold_max)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    volume = df["volume"].to_numpy()

    atr_prev = ind["atr_prev"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    vol_avg = ind["vol_avg"].to_numpy()
    drop = ind["drop"].to_numpy()
    drop_threshold = ind["drop_threshold"].to_numpy()

    valid = ~np.isnan(atr_prev) & ~np.isnan(vol_avg)

    cond_drop = valid & (drop > drop_threshold)
    cond_close_pos = valid & (close_pos > frac_cierre)
    cond_vol = valid & (volume > vol_mult * vol_avg)

    raw_entry = cond_drop & cond_close_pos & cond_vol

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for t in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close[t] >= entry_close + k_target * entry_atr
            hit_stop = close[t] < entry_low - 0.5 * entry_atr
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[t] = True
                in_position = False
                entry_close = np.nan
                entry_low = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if raw_entry[t] and not np.isnan(atr_prev[t]):
            entries[t] = True
            in_position = True
            entry_close = close[t]
            entry_low = low[t]
            entry_atr = atr_prev[t]
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s