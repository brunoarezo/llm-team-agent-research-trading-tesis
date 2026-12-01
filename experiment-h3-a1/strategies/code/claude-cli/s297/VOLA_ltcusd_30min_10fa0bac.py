import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 30, "int"),
    "lookback_n": (40, 200, "int"),
    "squeeze_q": (0.3, 0.8, "float"),
    "hold_bars": (4, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, lookback_n, squeeze_q, hold_bars):
    atr = _atr(df, atr_n)
    atr_median = atr.rolling(lookback_n, min_periods=lookback_n).median()
    squeeze_threshold = squeeze_q * atr_median
    is_squeeze = atr < squeeze_threshold

    prior_high = df["high"].rolling(atr_n, min_periods=atr_n).max().shift(1)
    prior_low = df["low"].rolling(atr_n, min_periods=atr_n).min().shift(1)

    breakout_up = df["close"] > prior_high
    breakout_down = df["close"] < prior_low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["squeeze_threshold"] = squeeze_threshold
    out["is_squeeze"] = is_squeeze.astype(float)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["breakout_up"] = breakout_up.astype(float)
    out["breakout_down"] = breakout_down.astype(float)
    return out


def generate_signals(df, atr_n, lookback_n, squeeze_q, hold_bars):
    ind = indicators(df, atr_n, lookback_n, squeeze_q, hold_bars)

    entries = (ind["is_squeeze"] == 1.0) & (ind["breakout_up"] == 1.0)
    entries = entries.fillna(False)

    exit_stop = (ind["breakout_down"] == 1.0).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    in_position = False
    hold_counter = 0
    stop_arr = exit_stop.to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            hold_counter += 1
            if stop_arr[i] or hold_counter >= hold_bars:
                exits_arr[i] = True
                in_position = False
                hold_counter = 0
        if not in_position and entries_arr[i]:
            in_position = True
            hold_counter = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits