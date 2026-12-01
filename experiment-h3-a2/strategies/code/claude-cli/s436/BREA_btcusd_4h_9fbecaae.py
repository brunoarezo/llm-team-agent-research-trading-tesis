import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (6, 48, "int"),
    "hour_start": (0, 20, "int"),
    "window_hours": (4, 16, "int"),
    "max_hold_bars": (2, 18, "int"),
}


def indicators(df, lookback_bars, hour_start, window_hours, max_hold_bars):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).max()
    vol_avg = volume.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    window_end = (hour_start + window_hours) % 24
    if window_end > hour_start:
        in_us_hours = (hour >= hour_start) & (hour < window_end)
    else:
        in_us_hours = (hour >= hour_start) | (hour < window_end)

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["vol_avg"] = vol_avg
    out["hour"] = hour
    out["in_us_hours"] = in_us_hours.astype(float)
    out["breakout_margin"] = close - prior_high
    out["volume_ratio"] = volume / vol_avg
    return out


def generate_signals(df, lookback_bars, hour_start, window_hours, max_hold_bars):
    ind = indicators(df, lookback_bars, hour_start, window_hours, max_hold_bars)

    close = df["close"]
    prior_high = ind["prior_high"]
    volume = df["volume"]
    vol_avg = ind["vol_avg"]
    in_us_hours = ind["in_us_hours"].astype(bool)

    valid = prior_high.notna() & vol_avg.notna()

    breakout = close > prior_high
    high_participation = volume > vol_avg

    entries = (breakout & in_us_hours & high_participation & valid).fillna(False)
    entries = entries.copy()
    entries.name = None

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    level_vals = prior_high.to_numpy()

    for i in entry_idx:
        level = level_vals[i]
        exit_pos = min(i + max_hold_bars, n - 1)
        exited = False
        for j in range(i + 1, exit_pos + 1):
            if close_vals[j] < level:
                exits.iloc[j] = True
                exited = True
                break
        if not exited:
            exits.iloc[exit_pos] = True

    entries = entries & ~exits

    return entries, exits