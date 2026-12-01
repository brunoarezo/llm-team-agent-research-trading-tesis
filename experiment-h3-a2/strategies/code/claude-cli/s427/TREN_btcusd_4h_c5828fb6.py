import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (20, 150, "int"),
    "exit_ema": (5, 40, "int"),
    "min_hold": (1, 15, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, entry_len, exit_ema, min_hold, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rolling_max = high.rolling(entry_len).max().shift(1)
    ema_fast = close.ewm(span=exit_ema, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_entry"] = rolling_max
    out["ema_fast"] = ema_fast
    out["atr24"] = atr24
    out["close"] = close
    return out


def generate_signals(df, entry_len, exit_ema, min_hold, stop_atr):
    ind = indicators(df, entry_len, exit_ema, min_hold, stop_atr)
    close = df["close"]

    rolling_max = ind["rolling_max_entry"]
    ema_fast = ind["ema_fast"]
    atr24 = ind["atr24"]

    breakout = close > rolling_max
    above_ema = close > ema_fast
    entry_signal = breakout & above_ema & rolling_max.notna() & ema_fast.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entry_signal_vals = entry_signal.values
    ema_fast_vals = ema_fast.values
    atr24_vals = atr24.values

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1

            stop_price = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)

            ema_exit = (
                bars_in_pos > min_hold
                and not np.isnan(ema_fast_vals[i])
                and close_vals[i] < ema_fast_vals[i]
            )

            if hit_stop or ema_exit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entry_signal_vals[i] and not np.isnan(atr24_vals[i]):
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                entry_price = close_vals[i]
                entry_atr = atr24_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits