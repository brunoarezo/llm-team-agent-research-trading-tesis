import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.2, 3.5, "float"),
    "drop_atr": (0.3, 1.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, range_mult, drop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    avg_range20 = bar_range.rolling(20).mean()

    close_prev = close.shift(1)
    drop_from_prev = close_prev - close

    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    volume_prev = volume.shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range20"] = avg_range20
    out["drop_from_prev"] = drop_from_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["volume_prev"] = volume_prev
    out["volume"] = volume
    out["range_mult_threshold"] = range_mult * avg_range20
    out["drop_atr_threshold"] = drop_atr * avg_range20

    return out


def generate_signals(df, range_mult, drop_atr, hold_bars):
    ind = indicators(df, range_mult, drop_atr, hold_bars)

    cond_range = ind["bar_range"] > ind["range_mult_threshold"]
    cond_drop = ind["drop_from_prev"] > ind["drop_atr_threshold"]
    cond_close_high = ind["close_pos_in_range"] > 0.6
    cond_vol_decay = ind["volume"] < ind["volume_prev"]

    capitulation_bar = cond_range & cond_drop & cond_close_high & cond_vol_decay
    capitulation_bar = capitulation_bar.fillna(False)

    entries = capitulation_bar.shift(1).fillna(False).astype(bool)

    entry_high = df["high"].where(capitulation_bar).shift(1)
    entry_high = entry_high.ffill()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = df["close"].values

    for idx in entry_idx:
        target_high = entry_high.iloc[idx]
        max_exit_idx = min(idx + hold_bars, n - 1)
        exit_pos = max_exit_idx
        for j in range(idx, max_exit_idx + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits