import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "decline_bars": (2, 8, "int"),
    "decline_k": (1.0, 3.5, "float"),
    "close_pos": (0.4, 0.8, "float"),
    "act_pct": (40, 85, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, decline_bars, decline_k, close_pos, act_pct, hold_bars):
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
    atr = tr.rolling(window=48, min_periods=48).mean()

    decline_move = close - close.shift(decline_bars)
    decline_threshold = -decline_k * atr

    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0, np.nan)

    act_percentile = volume.rolling(window=250, min_periods=250).apply(
        lambda x: (x < x.iloc[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else np.nan,
        raw=False,
    )

    decline_high = high.rolling(window=decline_bars, min_periods=decline_bars).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["decline_move"] = decline_move
    out["decline_threshold"] = decline_threshold
    out["close_position"] = close_position
    out["act_percentile"] = act_percentile
    out["decline_high"] = decline_high
    return out


def generate_signals(df, decline_bars, decline_k, close_pos, act_pct, hold_bars):
    ind = indicators(df, decline_bars, decline_k, close_pos, act_pct, hold_bars)
    close = df["close"]

    decline_cond = ind["decline_move"] <= ind["decline_threshold"]
    absorption_cond = ind["close_position"] >= close_pos
    activity_cond = ind["act_percentile"] >= act_pct

    entries = decline_cond & absorption_cond & activity_cond
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for idx in entry_idx:
        decline_high_at_entry = ind["decline_high"].iloc[idx]
        time_exit_idx = idx + hold_bars
        exit_pos = None

        if not pd.isna(decline_high_at_entry):
            start = idx + 1
            end = min(idx + hold_bars, n - 1)
            if start <= end:
                segment = close.iloc[start:end + 1]
                breakout = segment[segment > decline_high_at_entry]
                if len(breakout) > 0:
                    exit_pos = breakout.index[0]

        if exit_pos is not None:
            exits.loc[exit_pos] = True
        elif time_exit_idx < n:
            exits.iloc[time_exit_idx] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits