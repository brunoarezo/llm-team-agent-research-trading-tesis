import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_pct": (0.70, 0.97, "float"),
    "act_pct": (0.70, 0.95, "float"),
    "lookback": (40, 300, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, range_pct, act_pct, lookback, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    position_in_range = (close - low) / bar_range.replace(0, np.nan)

    range_rank = bar_range.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x.iloc[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=False,
    )
    act_rank = volume.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x.iloc[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=False,
    )

    bearish = (close < open_).astype(float)
    lower_third = (position_in_range <= (1.0 / 3.0)).astype(float)

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "position_in_range": position_in_range,
            "range_rank": range_rank,
            "act_rank": act_rank,
            "bearish": bearish,
            "lower_third": lower_third,
            "range_mid": (high + low) / 2.0,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_pct, act_pct, lookback, hold_bars):
    ind = indicators(df, range_pct, act_pct, lookback, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_bearish = ind["bearish"] > 0.5
    cond_range = ind["range_rank"] >= range_pct
    cond_act = ind["act_rank"] >= act_pct
    cond_lower_third = ind["lower_third"] > 0.5

    entries = cond_bearish & cond_range & cond_act & cond_lower_third
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    range_mid_arr = ind["range_mid"].to_numpy()
    high_arr = high.to_numpy()

    for i in entry_idx:
        mid = range_mid_arr[i]
        exit_pos = None
        end_pos = min(i + hold_bars, n - 1)
        # scan bars strictly after the entry bar, up to and including the
        # fixed-horizon exit bar, for an earlier midpoint recovery
        for j in range(i + 1, end_pos + 1):
            if high_arr[j] >= mid:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end_pos
        exits.iloc[exit_pos] = True

    return entries, exits