import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_len": (20, 200, "int"),
    "atr_len": (10, 100, "int"),
    "trail_atr_mult": (1.0, 5.0, "float"),
    "vol_confirm_mult": (0.5, 2.0, "float"),
    "max_hold_bars": (48, 400, "int"),
}


def indicators(df, breakout_len, atr_len, trail_atr_mult, vol_confirm_mult, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    rolling_high = close.shift(1).rolling(breakout_len, min_periods=breakout_len).max()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    vol_avg = volume.rolling(48, min_periods=48).mean()
    vol_ratio = volume / vol_avg

    breakout_signal = (close > rolling_high) & (vol_ratio > vol_confirm_mult)

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout_signal"] = breakout_signal.astype(float)

    return out


def generate_signals(df, breakout_len, atr_len, trail_atr_mult, vol_confirm_mult, max_hold_bars):
    ind = indicators(
        df,
        breakout_len=breakout_len,
        atr_len=atr_len,
        trail_atr_mult=trail_atr_mult,
        vol_confirm_mult=vol_confirm_mult,
        max_hold_bars=max_hold_bars,
    )

    close = df["close"]
    atr = ind["atr"]
    breakout_signal = ind["breakout_signal"].astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    signal_vals = breakout_signal.values

    in_position = False
    entry_idx = -1
    peak_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if signal_vals[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                peak_since_entry = close_vals[i]
        else:
            peak_since_entry = max(peak_since_entry, close_vals[i])
            atr_i = atr_vals[i]
            trail_stop = peak_since_entry - trail_atr_mult * atr_i if not np.isnan(atr_i) else -np.inf

            bars_held = i - entry_idx
            hit_stop = close_vals[i] < trail_stop
            hit_time = bars_held >= max_hold_bars

            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                peak_since_entry = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits