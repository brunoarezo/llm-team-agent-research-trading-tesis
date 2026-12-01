import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),
    "tr_mult": (1.5, 4.0, "float"),
    "pos_in_range": (0.15, 0.5, "float"),
    "target_mult": (0.5, 2.0, "float"),
    "max_bars": (4, 24, "int"),
}


def indicators(df, atr_period, tr_mult, pos_in_range, target_mult, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    tr_ratio = tr / atr_prev

    panic_bar = (
        (tr_ratio >= tr_mult)
        & (close_pos <= pos_in_range)
        & (close < close.shift(1))
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_pos"] = close_pos
    out["tr_ratio"] = tr_ratio
    out["panic_bar"] = panic_bar
    return out


def generate_signals(df, atr_period, tr_mult, pos_in_range, target_mult, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_period, tr_mult, pos_in_range, target_mult, max_bars)
    panic_bar = ind["panic_bar"] == 1.0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_close = np.nan
    atr_at_entry = np.nan
    bars_held = 0

    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    panic_arr = panic_bar.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    for t in range(n):
        if in_position:
            bars_held += 1
            hit_high = close_arr[t] >= entry_high
            hit_target = (
                not np.isnan(atr_at_entry)
                and close_arr[t] >= entry_close + target_mult * atr_at_entry
            )
            hit_time = bars_held >= max_bars

            if hit_high or hit_target or hit_time:
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_close = np.nan
                atr_at_entry = np.nan
                bars_held = 0
            continue

        if panic_arr[t]:
            entries.iloc[t] = True
            in_position = True
            entry_idx = t
            entry_high = high_arr[t]
            entry_close = close_arr[t]
            atr_at_entry = atr_arr[t]
            bars_held = 0

    return entries, exits