import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (3, 25, "int"),
    "ret_thr": (0.02, 0.12, "float"),
    "hold_bars": (1, 18, "int"),
    "target_frac": (0.2, 1.2, "float"),
}


def indicators(df, lookback_bars, ret_thr, hold_bars, target_frac):
    close = df["close"]
    open_ = df["open"]

    cum_return = close / close.shift(lookback_bars) - 1
    stabilized = ((close > open_) & (close > close.shift(1))).astype(float)
    signal_trigger = (cum_return <= -ret_thr).astype(float)
    target_level = close * (1 + ret_thr * target_frac)

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "stabilized": stabilized,
            "signal_trigger": signal_trigger,
            "target_level": target_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_bars, ret_thr, hold_bars, target_frac):
    close = df["close"].values
    open_ = df["open"].values
    low = df["low"].values
    n = len(df)

    cum_return = (df["close"] / df["close"].shift(lookback_bars) - 1).values
    prev_close = df["close"].shift(1).values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_price = 0.0
    target_price = 0.0

    for i in range(n):
        if not in_position:
            r = cum_return[i]
            pc = prev_close[i]
            if (
                not np.isnan(r)
                and not np.isnan(pc)
                and r <= -ret_thr
                and close[i] > open_[i]
                and close[i] > pc
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                stop_price = low[i] * 0.99
                target_price = entry_price * (1 + ret_thr * target_frac)
        else:
            bars_held = i - entry_idx
            exit_now = False
            if bars_held >= hold_bars:
                exit_now = True
            elif close[i] >= target_price:
                exit_now = True
            elif close[i] < stop_price:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )