import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_prev_bars": (2, 12, "int"),
    "hold_bars": (2, 16, "int"),
    "us_open_hour": (13, 15, "int"),
}


def _session_open_bar(df, us_open_hour):
    hours = df.index.hour
    is_open_bar = hours == us_open_hour
    prev_hours = pd.Series(hours, index=df.index).shift(1)
    is_first_of_day = is_open_bar & (prev_hours != us_open_hour)
    return pd.Series(is_first_of_day, index=df.index)


def indicators(df, k_prev_bars, hold_bars, us_open_hour):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_us_open_bar = _session_open_bar(df, us_open_hour)

    prev_high_k = high.shift(1).rolling(window=k_prev_bars, min_periods=k_prev_bars).max()

    bullish_open_bar = (close > open_) & (close > prev_high_k)

    signal_bar = bullish_open_bar & is_us_open_bar

    signal_low = low.where(signal_bar)
    signal_low_active = signal_low.ffill()

    out = pd.DataFrame(index=df.index)
    out["is_us_open_bar"] = is_us_open_bar.astype(float)
    out["prev_high_k"] = prev_high_k
    out["bullish_open_bar"] = bullish_open_bar.astype(float)
    out["signal_bar"] = signal_bar.astype(float)
    out["signal_low_active"] = signal_low_active
    return out


def generate_signals(df, k_prev_bars, hold_bars, us_open_hour):
    ind = indicators(df, k_prev_bars, hold_bars, us_open_hour)

    signal_bar = ind["signal_bar"].astype(bool)

    entries = signal_bar.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = df["low"].to_numpy()
    signal_low_arr = ind["signal_low_active"].to_numpy()

    for i in entry_idx:
        invalidation_level = signal_low_arr[i]

        time_exit = min(i + hold_bars, n - 1)

        exit_idx = time_exit
        j = i + 1
        while j <= time_exit:
            if not np.isnan(invalidation_level) and low_arr[j] < invalidation_level:
                exit_idx = j
                break
            j += 1

        exits.iloc[exit_idx] = True

    return entries, exits