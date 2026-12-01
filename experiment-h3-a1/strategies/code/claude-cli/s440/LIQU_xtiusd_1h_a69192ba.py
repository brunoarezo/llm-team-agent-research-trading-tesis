import pandas as pd
import numpy as np

PARAM_SPACE = {
    "release_hour_utc": (10, 20, "int"),
    "drop_threshold": (0.001, 0.02, "float"),
    "entry_offset_bars": (1, 5, "int"),
    "hold_bars": (1, 12, "int"),
    "take_pct": (0.002, 0.03, "float"),
}


def _is_release_bar(index, release_hour_utc):
    is_wed = index.weekday == 2
    is_hour = index.hour == release_hour_utc
    return is_wed & is_hour


def indicators(df, release_hour_utc, drop_threshold, entry_offset_bars, hold_bars, take_pct):
    idx = df.index
    release_mask = _is_release_bar(idx, release_hour_utc)

    # relative drop of the release bar itself (close vs open), only defined
    # on release bars, NaN elsewhere. Uses only data within the bar itself.
    bar_rel_drop = (df["open"] - df["close"]) / df["open"]
    release_drop = pd.Series(np.where(release_mask, bar_rel_drop, np.nan), index=idx)

    # propagate the most recent release bar's drop value forward using only
    # past/current information (ffill never looks ahead).
    release_drop_ffill = release_drop.ffill()

    # bars elapsed since the most recent release bar (0 on the release bar
    # itself, growing afterward). Computed causally.
    release_bar_id = pd.Series(np.where(release_mask, np.arange(len(idx)), np.nan), index=idx).ffill()
    bars_since_release = pd.Series(np.arange(len(idx)), index=idx) - release_bar_id

    out = pd.DataFrame(index=idx)
    out["release_mask"] = release_mask.astype(float)
    out["release_drop_ffill"] = release_drop_ffill
    out["bars_since_release"] = bars_since_release
    return out


def generate_signals(df, release_hour_utc, drop_threshold, entry_offset_bars, hold_bars, take_pct):
    ind = indicators(df, release_hour_utc, drop_threshold, entry_offset_bars, hold_bars, take_pct)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    bars_since = ind["bars_since_release"].to_numpy()
    drop_val = ind["release_drop_ffill"].to_numpy()
    close = df["close"].to_numpy()

    # Entry: the bar exactly entry_offset_bars after the most recent release
    # bar, provided that release bar's drop exceeded the threshold.
    is_entry_bar = bars_since == entry_offset_bars
    qualifies = drop_val >= drop_threshold
    entry_mask = is_entry_bar & qualifies & ~np.isnan(drop_val)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_i = -1

    for i in range(n):
        if not in_position and entry_mask[i]:
            entries_arr[i] = True
            in_position = True
            entry_price = close[i]
            entry_i = i
            continue

        if in_position:
            held = i - entry_i
            gain = (close[i] - entry_price) / entry_price
            if held >= hold_bars or gain >= take_pct:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits