import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "k_atr": (1.5, 5.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "target_frac": (0.2, 0.9, "float"),
    "hold_max": (2, 24, "int"),
}


def indicators(df, atr_n, k_atr, vol_mult, target_frac, hold_max):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close

    vol_avg = volume.shift(1).rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    drop_in_atr = bar_return / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["drop_in_atr"] = drop_in_atr
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["bar_range"] = high - low
    return out


def generate_signals(df, atr_n, k_atr, vol_mult, target_frac, hold_max):
    ind = indicators(df, atr_n, k_atr, vol_mult, target_frac, hold_max)

    extreme_drop = ind["drop_in_atr"] < -k_atr
    anomalous_activity = ind["vol_ratio"] > vol_mult
    weak_close = ind["close_pos"] < (1.0 / 3.0)

    entries = (extreme_drop & anomalous_activity & weak_close).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    entry_arr = entries.to_numpy()
    bar_range_arr = ind["bar_range"].to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if high[i] >= target_price or bars_held >= hold_max:
                exits[i] = True
                in_position = False

        if entry_arr[i] and not in_position:
            entry_idx = i
            entry_close = close[i]
            rng = bar_range_arr[i]
            if np.isnan(rng):
                rng = 0.0
            target_price = entry_close + target_frac * rng
            bars_held = 0
            in_position = True

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series