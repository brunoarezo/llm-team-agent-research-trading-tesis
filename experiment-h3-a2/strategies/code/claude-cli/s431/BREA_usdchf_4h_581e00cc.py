import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (10, 70, "int"),
    "atr_stop": (1.0, 5.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, donchian_len, atr_stop, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    exit_len = max(2, donchian_len // 2)

    upper_channel = close.rolling(donchian_len, min_periods=donchian_len).max()
    lower_channel = close.rolling(exit_len, min_periods=exit_len).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["atr"] = atr
    out["breakout_up"] = (close > upper_channel.shift(1)).astype(float)
    out["breakdown_exit"] = (close < lower_channel.shift(1)).astype(float)

    return out


def generate_signals(df, donchian_len, atr_stop, max_hold):
    close = df["close"]
    n = len(df)

    ind = indicators(df, donchian_len, atr_stop, max_hold)
    upper_channel_prev = ind["upper_channel"].shift(1)
    lower_channel_prev = ind["lower_channel"].shift(1)
    atr = ind["atr"]

    raw_entry = close > upper_channel_prev
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    lower_prev_vals = lower_channel_prev.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            # signal generated on bar i-1's close break; actual entry executes on bar i
            if i > 0 and raw_entry_vals[i - 1]:
                in_position = True
                entry_idx = i
                highest_since_entry = close_vals[i]
                entries.iloc[i] = True
                continue
        else:
            highest_since_entry = max(highest_since_entry, close_vals[i])

            cond_channel = (
                not np.isnan(lower_prev_vals[i]) and close_vals[i] < lower_prev_vals[i]
            )

            cond_atr_stop = False
            if not np.isnan(atr_vals[i]):
                cond_atr_stop = close_vals[i] < (highest_since_entry - atr_stop * atr_vals[i])

            bars_held = i - entry_idx
            cond_time = bars_held >= max_hold

            if cond_channel or cond_atr_stop or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf

    return entries, exits