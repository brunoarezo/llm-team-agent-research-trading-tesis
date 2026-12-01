import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "comp_ratio": (0.4, 0.9, "float"),
    "act_ratio": (1.0, 2.5, "float"),
    "hold_max": (5, 30, "int"),
    "atr_mult": (0.2, 1.2, "float"),
}


def indicators(df, n, comp_ratio, act_ratio, hold_max, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_high = high.rolling(n).max()
    range_low = low.rolling(n).min()
    range_width = range_high - range_low

    median_width = range_width.rolling(200, min_periods=50).median()
    is_contracted = range_width < (comp_ratio * median_width)

    # rango previo a la barra actual (para evitar usar el propio extremo de la barra de ruptura)
    prior_range_high = range_high.shift(1)
    prior_range_low = range_low.shift(1)
    prior_contracted = is_contracted.shift(1)
    prior_median_width = median_width.shift(1)

    avg_volume_n = volume.rolling(n).mean().shift(1)
    high_activity = volume > (act_ratio * avg_volume_n)

    false_break_down = (
        (low < prior_range_low)
        & (close > prior_range_low)
        & prior_contracted.fillna(False)
        & high_activity
    )

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    midpoint = prior_range_low + (prior_range_high - prior_range_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["range_high"] = prior_range_high
    out["range_low"] = prior_range_low
    out["range_width"] = range_width
    out["median_width"] = prior_median_width
    out["is_contracted"] = prior_contracted.astype(float)
    out["avg_volume_n"] = avg_volume_n
    out["high_activity"] = high_activity.astype(float)
    out["false_break_down"] = false_break_down.astype(float)
    out["atr14"] = atr14
    out["midpoint"] = midpoint
    return out


def generate_signals(df, n, comp_ratio, act_ratio, hold_max, atr_mult):
    ind = indicators(df, n, comp_ratio, act_ratio, hold_max, atr_mult)
    close = df["close"]

    false_break_prev = ind["false_break_down"].shift(1).fillna(0).astype(bool)
    confirm_close = close > ind["range_low"].shift(1)

    entries = false_break_prev & confirm_close
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_range_low = np.nan

    range_low_arr = ind["range_low"].shift(1).to_numpy()
    midpoint_arr = ind["midpoint"].shift(1).to_numpy()
    range_high_arr = ind["range_high"].shift(1).to_numpy()
    atr_arr = ind["atr14"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            target_mid = midpoint_arr[entry_idx]
            target_high = range_high_arr[entry_idx]
            invalid_level = entry_range_low - atr_mult * atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan

            hit_target = False
            if not np.isnan(target_mid) and close_arr[i] >= target_mid:
                hit_target = True
            if not np.isnan(target_high) and close_arr[i] >= target_high:
                hit_target = True

            invalidated = (
                not np.isnan(invalid_level) and close_arr[i] < invalid_level
            )
            timed_out = bars_held >= hold_max

            if hit_target or invalidated or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_range_low = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_range_low = range_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & (~exits)

    return entries, exits