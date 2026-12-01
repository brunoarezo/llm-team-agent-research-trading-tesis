import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "k_atr": (0.8, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "ma_slow": (30, 150, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, atr_n, k_atr, vol_mult, ma_slow, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    bar_return = (close - df["open"]) / close.shift(1).replace(0, np.nan)

    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    ma_slow_line = close.rolling(ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["vol_ratio"] = vol_ratio
    out["ma_slow"] = ma_slow_line
    return out


def generate_signals(df, atr_n, k_atr, vol_mult, ma_slow, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, k_atr, vol_mult, ma_slow, hold_max)
    atr = ind["atr"]
    close_pos = ind["close_pos"]
    bar_return = ind["bar_return"]
    vol_ratio = ind["vol_ratio"]
    ma_slow_line = ind["ma_slow"]

    cond_bearish_bar = close < open_
    cond_close_pos = close_pos < 0.35
    cond_capitulation_return = bar_return < (-k_atr * atr / close)
    cond_volume = vol_ratio > vol_mult
    cond_uptrend = close > ma_slow_line

    entry_signal = (
        cond_bearish_bar
        & cond_close_pos
        & cond_capitulation_return
        & cond_volume
        & cond_uptrend
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entry_sig_vals = entry_signal.values
    atr_vals = atr.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_hit = close_vals[i] > entry_high
            stop_hit = close_vals[i] < (entry_low - 1.0 * entry_atr) if not np.isnan(entry_atr) else False
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
            continue

        if entry_sig_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            entry_atr = atr_vals[i]

    return entries, exits