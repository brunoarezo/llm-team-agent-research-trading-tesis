import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (5, 20, "int"),
    "slow_len": (20, 60, "int"),
    "atr_len": (7, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, fast_len, slow_len, atr_len, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=fast_len, adjust=False).mean()
    ema_slow = close.ewm(span=slow_len, adjust=False).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False).mean()
    atr_ref = atr.shift(atr_len)
    atr_expansion = atr - atr_ref

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["atr_expansion"] = atr_expansion
    return out


def generate_signals(df, fast_len, slow_len, atr_len, stop_atr, hold_max):
    close = df["close"]
    ind = indicators(df, fast_len, slow_len, atr_len, stop_atr, hold_max)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    atr = ind["atr"]
    atr_expansion = ind["atr_expansion"]

    above = ema_fast > ema_slow
    below = ema_fast < ema_slow

    # cruce confirmado en la barra cerrada anterior
    cross_up_prev = (above.shift(1) & below.shift(2)).fillna(False)
    cross_down_prev = (below.shift(1) & above.shift(2)).fillna(False)

    vol_expanding_prev = (atr_expansion.shift(1) > 0).fillna(False)

    entries = (cross_up_prev & vol_expanding_prev).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values
    cross_down_vals = cross_down_prev.values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * entry_atr
            exit_signal = (
                cross_down_vals[i]
                or (close_vals[i] < stop_level)
                or (bars_in_trade >= hold_max)
            )
            if exit_signal:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits