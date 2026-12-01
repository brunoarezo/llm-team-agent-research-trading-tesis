import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_n": (10, 60, "int"),
    "tick_mult": (1.2, 3.5, "float"),
    "low_n": (5, 40, "int"),
    "close_pos_thresh": (0.1, 0.4, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, tick_n, tick_mult, low_n, close_pos_thresh, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_sma = volume.rolling(tick_n, min_periods=tick_n).mean()
    vol_ratio = volume / vol_sma

    rolling_low_close = close.rolling(low_n, min_periods=low_n).min()
    is_local_min = (close <= rolling_low_close)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    rolling_max_prev = close.rolling(hold_bars, min_periods=hold_bars).max()

    out = pd.DataFrame(
        {
            "vol_sma": vol_sma,
            "vol_ratio": vol_ratio,
            "rolling_low_close": rolling_low_close,
            "is_local_min": is_local_min.astype(float),
            "close_pos": close_pos,
            "rolling_max_prev": rolling_max_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, tick_n, tick_mult, low_n, close_pos_thresh, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_sma = volume.rolling(tick_n, min_periods=tick_n).mean()
    vol_ratio_prev = (volume / vol_sma).shift(1)

    rolling_low_close = close.rolling(low_n, min_periods=low_n).min()
    is_local_min_prev = (close <= rolling_low_close).shift(1)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos_prev = close_pos.shift(1)

    volume_spike = vol_ratio_prev > tick_mult
    local_min_cond = is_local_min_prev.fillna(False).astype(bool)
    lower_quartile_cond = close_pos_prev < close_pos_thresh

    entries = (volume_spike & local_min_cond & lower_quartile_cond).fillna(False)

    rolling_max_prev_hold = close.rolling(hold_bars, min_periods=hold_bars).max()

    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    close_vals = close.to_numpy()
    ref_max_vals = rolling_max_prev_hold.to_numpy()

    for i in entry_idx:
        entry_pos = i + 1
        if entry_pos >= n:
            continue
        ref_max = ref_max_vals[i]
        if np.isnan(ref_max):
            ref_max = -np.inf
        exit_pos = None
        last_pos = min(entry_pos + hold_bars, n - 1)
        for j in range(entry_pos, last_pos + 1):
            if close_vals[j] > ref_max:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last_pos
        exits.iloc[exit_pos] = True

    return entries, exits