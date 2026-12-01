import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_win": (80, 700, "int"),
    "contain_frac": (0.3, 0.9, "float"),
    "exp_mult": (1.5, 4.5, "float"),
    "hold_max": (40, 360, "int"),
}


def indicators(df, trend_win, contain_frac, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_range = (prev_high - prev_low)
    cur_range = (high - low)

    contained_high = (high <= prev_high)
    contained_low = (low >= prev_low)
    contained_range = (cur_range <= contain_frac * prev_range)

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["contained_high"] = contained_high.astype(float)
    out["contained_low"] = contained_low.astype(float)
    out["contained_range"] = contained_range.astype(float)
    out["bar_range"] = cur_range
    out["atr50"] = atr50
    return out


def generate_signals(df, trend_win, contain_frac, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, trend_win, contain_frac, exp_mult, hold_max)
    sma_trend = ind["sma_trend"]
    atr50 = ind["atr50"]

    is_midnight = (df.index.hour == 0) & (df.index.minute == 0)

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_range = (prev_high - prev_low)
    cur_range = (high - low)

    trend_gate = close > sma_trend
    contain_gate = (
        (high <= prev_high)
        & (low >= prev_low)
        & (cur_range <= contain_frac * prev_range)
    )

    entry_cond = trend_gate & contain_gate & (~is_midnight)
    entry_cond = entry_cond.fillna(False)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr50_arr = atr50.to_numpy()
    midnight_arr = is_midnight.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_stop = np.nan
    entry_price = np.nan
    frozen_atr = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i] and not np.isnan(atr50_arr[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_stop = low_arr[i]
                entry_price = close_arr[i]
                frozen_atr = atr50_arr[i]
                bars_held = 0
        else:
            bars_held = i - entry_idx
            triggered = False

            if close_arr[i] < entry_stop:
                triggered = True
            elif (not np.isnan(frozen_atr)) and (
                (high_arr[i] - low_arr[i]) > exp_mult * frozen_atr
            ) and (close_arr[i] > entry_price):
                triggered = True
            elif bars_held >= hold_max:
                triggered = True

            if triggered:
                if midnight_arr[i]:
                    exit_i = i + 1 if i + 1 < n else i
                    exits[exit_i] = True
                else:
                    exits[i] = True
                in_position = False
                entry_idx = -1
                entry_stop = np.nan
                entry_price = np.nan
                frozen_atr = np.nan
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s