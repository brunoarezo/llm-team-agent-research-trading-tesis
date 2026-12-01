import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 60, "int"),
    "entry_channel": (10, 60, "int"),
    "exit_channel": (5, 40, "int"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, lookback_bars, entry_channel, exit_channel, max_hold):
    close = df["close"]

    momentum = close - close.shift(lookback_bars)

    entry_upper = close.shift(1).rolling(entry_channel).max()
    exit_lower = close.shift(1).rolling(exit_channel).min()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["entry_upper"] = entry_upper
    out["exit_lower"] = exit_lower
    return out


def generate_signals(df, lookback_bars, entry_channel, exit_channel, max_hold):
    close = df["close"]

    ind = indicators(df, lookback_bars, entry_channel, exit_channel, max_hold)
    momentum = ind["momentum"]
    entry_upper = ind["entry_upper"]
    exit_lower = ind["exit_lower"]

    momentum_positive = momentum > 0
    breakout_up = close > entry_upper
    entries_raw = (momentum_positive & breakout_up).fillna(False)

    breakdown = (close < exit_lower).fillna(False)
    momentum_negative = (momentum < 0).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    momentum_neg_arr = momentum_negative.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = breakdown_arr[i] or momentum_neg_arr[i] or (bars_in_position >= max_hold)
            if exit_signal:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits