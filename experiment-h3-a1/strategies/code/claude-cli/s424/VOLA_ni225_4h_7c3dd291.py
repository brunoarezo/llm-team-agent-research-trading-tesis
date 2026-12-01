import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_fast": (5, 30, "int"),
    "atr_slow": (40, 130, "int"),
    "squeeze_ratio": (0.5, 0.95, "float"),
    "breakout_n": (10, 45, "int"),
    "trail_atr": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_fast, atr_slow, squeeze_ratio, breakout_n, trail_atr):
    atr_f = _atr(df, atr_fast)
    atr_s = _atr(df, atr_slow)
    compression_ratio = atr_f / atr_s
    # Canal de Donchian superior calculado SOLO con información hasta t-1
    donchian_high = df["high"].rolling(breakout_n, min_periods=breakout_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_f
    out["atr_slow"] = atr_s
    out["compression_ratio"] = compression_ratio
    out["donchian_high"] = donchian_high
    out["squeezed"] = compression_ratio < squeeze_ratio
    return out


def generate_signals(df, atr_fast, atr_slow, squeeze_ratio, breakout_n, trail_atr):
    ind = indicators(df, atr_fast, atr_slow, squeeze_ratio, breakout_n, trail_atr)

    # Régimen comprimido evaluado en t-1 (sin mirar al futuro)
    squeezed_prev = ind["squeezed"].shift(1).fillna(False)
    breakout_up = df["close"] > ind["donchian_high"]

    raw_entry = (squeezed_prev & breakout_up).fillna(False)

    atr_f = ind["atr_fast"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    atr_f_arr = atr_f.to_numpy()

    in_position = False
    bars_in_pos = 0
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close[i] > highest_since_entry:
                highest_since_entry = close[i]

            atr_val = atr_f_arr[i]
            trail_level = (
                highest_since_entry - trail_atr * atr_val
                if not math.isnan(atr_val)
                else -np.inf
            )

            stop_hit = close[i] < trail_level
            time_stop = bars_in_pos >= 60

            if stop_hit or time_stop:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                highest_since_entry = -np.inf
                continue

        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                highest_since_entry = close[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits