import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (10, 50, "int"),
    "range_mult": (1.0, 3.5, "float"),
    "extreme_mult": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (3, 12, "int"),
}


def _core(df, atr_period, range_mult, extreme_mult, vol_mult, hold_bars):
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df["volume"]

    prev_close = c.shift(1)
    tr = pd.concat(
        [h - l, (h - prev_close).abs(), (l - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rng = h - l
    r0 = rng.shift(2)
    r1 = rng.shift(1)
    r2 = rng

    increasing_range = (r2 > r1) & (r1 > r0)
    down0 = c.shift(2) < o.shift(2)
    down1 = c.shift(1) < o.shift(1)
    down2 = c < o
    three_bar_expansion_down = increasing_range & down0 & down1 & down2

    expansion_threshold = range_mult * atr
    expansion_confirmed = r2 > expansion_threshold

    lower_third_level = l + rng / 3.0
    in_lower_third = c <= lower_third_level

    close_t3 = c.shift(3)
    extreme_level = close_t3 - extreme_mult * atr
    extreme_drop = l <= extreme_level

    vol3 = v.rolling(3, min_periods=3).sum()
    vol3_baseline = vol3.shift(1).rolling(30, min_periods=30).median()
    vol_confirmed = vol3 > (vol_mult * vol3_baseline)

    entries_raw = (
        three_bar_expansion_down
        & expansion_confirmed
        & in_lower_third
        & extreme_drop
        & vol_confirmed
    )
    entries = entries_raw.fillna(False)

    n = len(df)
    positions_arr = np.arange(n)
    entry_pos = pd.Series(
        np.where(entries.values, positions_arr, np.nan), index=df.index
    ).ffill()
    has_open_ref = entry_pos.notna()
    bars_since_entry = pd.Series(positions_arr, index=df.index) - entry_pos

    entry_low = l.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    stop_level = entry_low - 0.75 * entry_atr

    compression_exit = (rng < atr).fillna(False)
    time_exit = ((bars_since_entry >= hold_bars) & has_open_ref).fillna(False)
    stop_exit = ((c < stop_level) & has_open_ref).fillna(False)

    exits = (compression_exit | time_exit | stop_exit).fillna(False)

    ind = pd.DataFrame(
        {
            "atr": atr,
            "range": rng,
            "expansion_threshold": expansion_threshold,
            "lower_third_level": lower_third_level,
            "extreme_level": extreme_level,
            "vol3": vol3,
            "vol3_baseline": vol3_baseline,
            "stop_level": stop_level,
            "bars_since_entry": bars_since_entry,
        },
        index=df.index,
    )

    return ind, entries, exits


def indicators(df, atr_period, range_mult, extreme_mult, vol_mult, hold_bars):
    ind, _, _ = _core(df, atr_period, range_mult, extreme_mult, vol_mult, hold_bars)
    return ind


def generate_signals(df, atr_period, range_mult, extreme_mult, vol_mult, hold_bars):
    _, entries, exits = _core(
        df, atr_period, range_mult, extreme_mult, vol_mult, hold_bars
    )
    return entries, exits