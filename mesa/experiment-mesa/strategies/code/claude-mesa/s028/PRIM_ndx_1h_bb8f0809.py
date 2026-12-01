import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (0.8, 3.0, "float"),
    "f": (0.3, 0.9, "float"),
    "h": (2, 4, "int"),
}


def indicators(df, g, f, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(100).mean()

    bar_range = high - low
    range_ratio = bar_range / atr
    close_position = (close - low) / bar_range.replace(0, np.nan)
    sell_wick_down = (low < prev_close).astype(float)

    hour = df.index.hour
    is_decision_bar = pd.Series(hour == 19, index=df.index)

    out = pd.DataFrame({
        "atr": atr,
        "bar_range": bar_range,
        "range_ratio": range_ratio,
        "close_position": close_position,
        "sell_wick_down": sell_wick_down,
        "is_decision_bar": is_decision_bar.astype(float),
        "hour": hour,
    }, index=df.index)
    return out


def generate_signals(df, g, f, h):
    ind = indicators(df, g, f, h)

    hour = df.index.hour

    is_decision_bar = ind["is_decision_bar"] > 0
    range_cond = ind["range_ratio"] >= g
    down_cond = df["low"] < df["close"].shift(1)
    recovered_cond = ind["close_position"] >= f

    entry_signal = is_decision_bar & range_cond & down_cond & recovered_cond
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    decision_high = np.nan
    last_entry_day = None

    close = df["close"].values
    high = df["high"].values
    idx_dates = df.index.date
    idx_hours = df.index.hour
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            early_exit = close[i] > decision_high
            forced_exit = idx_hours[i] >= 23
            time_exit = bars_held >= h
            if early_exit or forced_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                decision_high = np.nan
            continue

        if entry_sig_vals[i]:
            day = idx_dates[i]
            if last_entry_day != day:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                decision_high = high[i]
                last_entry_day = day

    return entries, exits