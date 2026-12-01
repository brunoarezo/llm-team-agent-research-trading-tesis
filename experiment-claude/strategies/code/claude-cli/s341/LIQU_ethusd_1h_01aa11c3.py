import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 50, "int"),
    "k_down": (0.8, 2.5, "float"),
    "vol_pct": (80.0, 99.0, "float"),
    "absorb_frac": (0.3, 0.7, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_len, k_down, vol_pct, absorb_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    atr = rng.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    down_open_close = open_ - close
    down_prev_close = close < close.shift(1)
    bar_drop = rng > (k_down * atr)
    drop_condition = (down_open_close > (k_down * atr)) | (down_prev_close & bar_drop)

    vol_window = volume.rolling(atr_len, min_periods=atr_len)
    vol_threshold = vol_window.apply(
        lambda x: np.percentile(x, vol_pct), raw=True
    ).shift(1)
    forced_activity = volume > vol_threshold

    bar_range = (high - low).replace(0, np.nan)
    absorption_ratio = (close - low) / bar_range
    absorption = absorption_ratio > absorb_frac

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_magnitude"] = down_open_close
    out["bar_range"] = rng
    out["vol_threshold"] = vol_threshold
    out["absorption_ratio"] = absorption_ratio
    out["drop_condition"] = drop_condition.astype(float)
    out["forced_activity"] = forced_activity.astype(float)
    out["absorption"] = absorption.astype(float)

    return out


def generate_signals(df, atr_len, k_down, vol_pct, absorb_frac, hold_max):
    ind = indicators(df, atr_len, k_down, vol_pct, absorb_frac, hold_max)

    signal_bar = (
        (ind["drop_condition"] > 0)
        & (ind["forced_activity"] > 0)
        & (ind["absorption"] > 0)
    )
    signal_bar = signal_bar.fillna(False)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    entries = signal_bar.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = np.nan
    signal_low = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if (
                close_arr[i] > signal_high
                or close_arr[i] < signal_low
                or bars_in_trade >= hold_max
            ):
                exits_arr[i] = True
                in_position = False
                signal_high = np.nan
                signal_low = np.nan
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            in_position = True
            signal_high = high_arr[i]
            signal_low = low_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits