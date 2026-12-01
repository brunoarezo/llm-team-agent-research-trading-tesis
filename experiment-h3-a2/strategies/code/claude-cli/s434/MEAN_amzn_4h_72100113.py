import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_bars": (1, 5, "int"),
    "close_loc_pct": (0.1, 0.5, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, down_bars, close_loc_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    close_loc = (close - low) / rng.replace(0, np.nan)
    close_loc = close_loc.fillna(1.0)

    close_down = close < close.shift(1)
    down_streak = close_down.astype(int)
    for _ in range(1, down_bars):
        down_streak = down_streak * close_down.shift(_ - 0).astype(int) if False else down_streak
    # compute running count of consecutive down closes ending at current bar
    streak = pd.Series(0, index=df.index, dtype=float)
    count = 0
    down_vals = close_down.fillna(False).values
    streak_vals = np.zeros(len(df))
    for i in range(len(df)):
        if down_vals[i]:
            count += 1
        else:
            count = 0
        streak_vals[i] = count
    streak = pd.Series(streak_vals, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close_loc"] = close_loc
    out["down_streak"] = streak
    return out


def generate_signals(df, down_bars, close_loc_pct, hold_bars):
    ind = indicators(df, down_bars, close_loc_pct, hold_bars)
    close_loc = ind["close_loc"]
    down_streak = ind["down_streak"]

    setup = (down_streak >= down_bars) & (close_loc <= close_loc_pct)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = df["close"].values
    high_vals = df["high"].values
    setup_vals = setup.values

    in_position = False
    entry_bar_high = np.nan
    bars_held = 0
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if i > 0 and setup_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_bar_high = high_vals[i]
                bars_held = 0
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_now = False
            if close_vals[i] > entry_bar_high:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_bar_high = np.nan
                entry_idx = -1

    return entries, exits