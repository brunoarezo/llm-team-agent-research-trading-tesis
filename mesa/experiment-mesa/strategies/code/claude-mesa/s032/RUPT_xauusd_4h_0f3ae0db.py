import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 60, "int"),
    "c_comp": (0.80, 0.90, "float"),
    "hold_max": (4, 10, "int"),
}


def indicators(df, N, c_comp, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    q75 = close.rolling(window=N, min_periods=N).quantile(0.75)
    median_n = close.rolling(window=N, min_periods=N).median()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr12 = tr.rolling(window=12, min_periods=12).mean()
    atr40 = tr.rolling(window=40, min_periods=40).mean()

    event_now = close > q75
    event_prev = prev_close <= q75.shift(1)
    fresh_cross = event_now & event_prev

    base_contracted_prev = atr12.shift(1) < (c_comp * atr40.shift(1))

    out = pd.DataFrame(index=df.index)
    out["q75"] = q75
    out["median_n"] = median_n
    out["atr12"] = atr12
    out["atr40"] = atr40
    out["atr12_shift1"] = atr12.shift(1)
    out["atr40_shift1"] = atr40.shift(1)
    out["event_now"] = event_now.astype(float)
    out["fresh_cross"] = fresh_cross.astype(float)
    out["base_contracted_prev"] = base_contracted_prev.astype(float)
    return out


def generate_signals(df, N, c_comp, hold_max):
    close = df["close"]
    index = df.index

    if hasattr(index, "hour"):
        hour = pd.Series(index.hour, index=index)
    else:
        hour = pd.Series(pd.to_datetime(index).hour, index=index)
    operable = hour != 0

    ind = indicators(df, N, c_comp, hold_max)
    q75 = ind["q75"]
    median_n = ind["median_n"]
    atr12 = ind["atr12"]
    atr40 = ind["atr40"]

    event_now = close > q75
    prev_close = close.shift(1)
    event_prev = prev_close <= q75.shift(1)
    fresh_cross = event_now & event_prev

    base_contracted_prev = atr12.shift(1) < (c_comp * atr40.shift(1))

    raw_entry = fresh_cross & base_contracted_prev & operable

    n = len(df)
    entries = pd.Series(False, index=index)
    exits = pd.Series(False, index=index)

    in_position = False
    bars_in_position = 0
    rearm_block_remaining = 0
    pending_exit = False

    close_vals = close.values
    median_vals = median_n.values
    operable_vals = operable.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        is_operable = bool(operable_vals[i])

        if in_position:
            bars_in_position += 1
            exit_cond = False
            if bars_in_position >= hold_max:
                exit_cond = True
            elif not np.isnan(median_vals[i]) and close_vals[i] < median_vals[i]:
                exit_cond = True

            if exit_cond:
                pending_exit = True

            if pending_exit and is_operable:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                pending_exit = False
                rearm_block_remaining = 2
                continue

        else:
            if rearm_block_remaining > 0:
                if is_operable:
                    rearm_block_remaining -= 1
                continue

            if is_operable and bool(raw_entry_vals[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits