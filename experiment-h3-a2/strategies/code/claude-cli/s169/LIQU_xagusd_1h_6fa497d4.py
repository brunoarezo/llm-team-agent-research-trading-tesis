import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tick_mult": (1.5, 4.0, "float"),
    "k_atr": (0.5, 3.0, "float"),
    "ma_long": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, tick_mult, k_atr, ma_long, hold_max, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_ma100 = volume.rolling(100, min_periods=100).mean()

    close_ma20 = close.rolling(20, min_periods=20).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    lower_band = close_ma20 - k_atr * atr

    close_ma_long = close.rolling(ma_long, min_periods=ma_long).mean()

    tick_spike = volume >= (tick_mult * vol_ma100)
    down_bar = close < close.shift(1)
    below_band = close < lower_band
    trend_ok = close > close_ma_long

    out = pd.DataFrame(index=df.index)
    out["vol_ma100"] = vol_ma100
    out["close_ma20"] = close_ma20
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["close_ma_long"] = close_ma_long
    out["tick_spike"] = tick_spike
    out["down_bar"] = down_bar
    out["below_band"] = below_band
    out["trend_ok"] = trend_ok
    return out


def generate_signals(df, tick_mult, k_atr, ma_long, hold_max, atr_period):
    ind = indicators(df, tick_mult, k_atr, ma_long, hold_max, atr_period)
    close = df["close"]
    low = df["low"]

    setup_prev = (
        ind["tick_spike"]
        & ind["down_bar"]
        & ind["below_band"]
        & ind["trend_ok"]
    )

    entries = setup_prev.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_ma20 = ind["close_ma20"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reverted = (not np.isnan(close_ma20[i])) and close_arr[i] >= close_ma20[i]
            timed_out = bars_held >= hold_max
            stopped = (not np.isnan(stop_level)) and close_arr[i] < stop_level

            if reverted or timed_out or stopped:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            if not np.isnan(atr_arr[i]):
                stop_level = low_arr[i] - 1.0 * atr_arr[i]
            else:
                stop_level = np.nan

    entries = entries & (~exits)

    return entries, exits