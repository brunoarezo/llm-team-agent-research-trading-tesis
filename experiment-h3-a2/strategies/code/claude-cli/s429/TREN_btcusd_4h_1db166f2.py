import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (20, 200, "int"),
    "pendiente_len": (3, 30, "int"),
    "exit_atr": (0.3, 3.0, "float"),
    "atr_len": (10, 80, "int"),
    "max_hold": (20, 500, "int"),
}


def indicators(df, ema_len, pendiente_len, exit_atr, atr_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema = close.ewm(span=ema_len, adjust=False).mean()
    ema_prev = ema.shift(pendiente_len)
    ema_slope = ema - ema_prev

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=atr_len, adjust=False).mean()

    exit_band = ema - exit_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["ema_slope"] = ema_slope
    out["atr"] = atr
    out["exit_band"] = exit_band
    out["close"] = close
    return out


def generate_signals(df, ema_len, pendiente_len, exit_atr, atr_len, max_hold):
    ind = indicators(df, ema_len, pendiente_len, exit_atr, atr_len, max_hold)
    close = df["close"]
    ema = ind["ema"]
    ema_slope = ind["ema_slope"]
    exit_band = ind["exit_band"]

    close_prev = close.shift(1)
    ema_prev = ema.shift(1)

    cross_up = (close_prev <= ema_prev) & (close > ema)
    slope_ok = ema_slope > 0
    entry_signal = cross_up & slope_ok

    below_exit_band = close < exit_band

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    exit_band_arr = below_exit_band.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            do_exit = exit_band_arr[i] or (bars_held >= max_hold)
            if do_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits