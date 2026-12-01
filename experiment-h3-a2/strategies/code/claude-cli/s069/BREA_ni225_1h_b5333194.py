import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (0, 23, "int"),
    "k": (0.1, 1.0, "float"),
    "atr_period": (10, 30, "int"),
    "close_position_thresh": (0.5, 0.8, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_apertura, k, atr_period, close_position_thresh, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    eps = 1e-9

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_return = close - open_
    norm_return = bar_return / (atr + eps)

    bar_range = high - low
    close_pos = (close - low) / (bar_range + eps)

    hours = pd.Series(df.index.hour, index=df.index)
    is_open_bar = (hours == hora_apertura).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "norm_return": norm_return,
            "close_pos": close_pos,
            "is_open_bar": is_open_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, k, atr_period, close_position_thresh, hold_bars):
    ind = indicators(df, hora_apertura, k, atr_period, close_position_thresh, hold_bars)

    is_open_bar = ind["is_open_bar"] > 0.5
    impulse_ok = ind["norm_return"] > k
    close_pos_ok = ind["close_pos"] > close_position_thresh
    raw_entry = (is_open_bar & impulse_ok & close_pos_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    low_vals = df["low"].values
    raw_vals = raw_entry.values

    in_position = False
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] < entry_low or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                bars_held = 0
        else:
            if raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_low = low_vals[i]
                bars_held = 0

    return entries, exits