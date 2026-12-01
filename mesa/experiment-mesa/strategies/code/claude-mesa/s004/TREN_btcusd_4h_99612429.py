import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_len": (4, 30, "int"),
    "trend_win": (40, 320, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, nr_len, trend_win, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = high - low

    close_shift_trend = close.shift(trend_win)
    trend_up = close - close_shift_trend

    narrow_range_min = rng.rolling(window=nr_len, min_periods=nr_len).min()
    is_narrow_range = (rng <= narrow_range_min).astype(float)

    vol_median_100 = volume.rolling(window=100, min_periods=100).median()
    low_volume = (volume - vol_median_100)

    bullish_bar = close - open_

    range_median_50 = rng.rolling(window=50, min_periods=50).median()
    expansion_threshold = 2.0 * range_median_50
    expansion_ratio = rng - expansion_threshold

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "rng": rng,
            "trend_up": trend_up,
            "narrow_range_min": narrow_range_min,
            "is_narrow_range": is_narrow_range,
            "vol_median_100": vol_median_100,
            "low_volume": low_volume,
            "bullish_bar": bullish_bar,
            "range_median_50": range_median_50,
            "expansion_threshold": expansion_threshold,
            "expansion_ratio": expansion_ratio,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, nr_len, trend_win, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, nr_len, trend_win, hold_max)

    rng = ind["rng"]
    hour = ind["hour"]

    not_midnight = hour != 0
    cond_trend = ind["trend_up"] > 0
    cond_narrow = rng <= ind["narrow_range_min"]
    cond_low_vol = volume < ind["vol_median_100"]
    cond_bull = close >= open_

    valid_data = (
        ind["trend_up"].notna()
        & ind["narrow_range_min"].notna()
        & ind["vol_median_100"].notna()
    )

    entry_signal = (
        not_midnight
        & cond_trend
        & cond_narrow
        & cond_low_vol
        & cond_bull
        & valid_data
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    rng_arr = rng.to_numpy()
    range_median_50_arr = ind["range_median_50"].to_numpy()
    hour_arr = hour.to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    bars_held = 0

    i = 0
    while i < n:
        if not in_position:
            if entry_signal_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                stop_level = low_arr[i]
                bars_held = 0
            i += 1
            continue

        # in position, evaluate exit conditions for bar i (i > entry_idx)
        bars_held = i - entry_idx

        should_exit = False

        # (a) stop: close below entry bar low
        if close_arr[i] < stop_level:
            should_exit = True

        # (b) objetivo: range expansion with close above entry price
        if not should_exit and not np.isnan(range_median_50_arr[i]):
            expansion_th = 2.0 * range_median_50_arr[i]
            if rng_arr[i] >= expansion_th and close_arr[i] > close_arr[entry_idx]:
                should_exit = True

        # (c) tope temporal
        if not should_exit and bars_held >= hold_max:
            should_exit = True

        if should_exit:
            if hour_arr[i] == 0:
                # defer exit to next bar's close
                if i + 1 < n:
                    exits[i + 1] = True
                    in_position = False
                    i += 2
                    continue
                else:
                    exits[i] = True
                    in_position = False
                    i += 1
                    continue
            else:
                exits[i] = True
                in_position = False
                i += 1
                continue

        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s