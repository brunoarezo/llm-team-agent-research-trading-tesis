import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.5, "float"),
    "tick_n": (10, 60, "int"),
    "close_pos": (0.10, 0.40, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, k_atr, tick_n, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - open_
    drop_threshold = -k_atr * atr

    tick_volume_max = volume.rolling(tick_n, min_periods=tick_n).max()
    is_tick_record = volume >= tick_volume_max

    bar_range = (high - low).replace(0.0, np.nan)
    close_location = (close - low) / bar_range
    close_location = close_location.fillna(1.0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["drop_threshold"] = drop_threshold
    out["tick_volume_max"] = tick_volume_max
    out["is_tick_record"] = is_tick_record.astype(float)
    out["close_location"] = close_location

    return out


def generate_signals(df, atr_n, k_atr, tick_n, close_pos, hold_max):
    ind = indicators(df, atr_n, k_atr, tick_n, close_pos, hold_max)

    panic_drop = ind["bar_return"] <= ind["drop_threshold"]
    tick_record = ind["is_tick_record"] >= 1.0
    lower_decile_close = ind["close_location"] <= close_pos

    entries = panic_drop & tick_record & lower_decile_close
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = df["high"]
    close = df["close"]

    entry_idxs = np.flatnonzero(entries.to_numpy())

    for start in entry_idxs:
        target = signal_high.iloc[start]
        last_idx = min(start + hold_max, n - 1)
        exit_pos = None
        for j in range(start + 1, last_idx + 1):
            if close.iloc[j] > target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last_idx
        exits.iloc[exit_pos] = True

    return entries, exits