import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window_hour_utc": (8, 20, "int"),
    "window_bars": (1, 6, "int"),
    "k": (0.3, 3.0, "float"),
    "H": (2, 20, "int"),
    "k2": (0.5, 3.0, "float"),
}


def indicators(df, window_hour_utc, window_bars, k, H, k2):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    minutes_of_day = df.index.hour * 60 + df.index.minute
    minutes_of_day = pd.Series(minutes_of_day, index=df.index)

    window_start_minute = window_hour_utc * 60
    window_end_minute = window_start_minute + window_bars * 30

    in_window = (minutes_of_day >= window_start_minute) & (minutes_of_day < window_end_minute)
    is_first_window_bar = minutes_of_day == window_start_minute
    is_last_window_bar = minutes_of_day == (window_end_minute - 30)

    day = df.index.floor("D")
    window_start_price_raw = pd.Series(
        np.where(is_first_window_bar, prev_close, np.nan), index=df.index
    )
    window_start_price = window_start_price_raw.groupby(day).ffill()

    window_return = (close - window_start_price) / window_start_price
    window_return = window_return.where(in_window)

    drop = window_start_price - close
    drop = drop.where(in_window)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["in_window"] = in_window.astype(int)
    out["is_last_window_bar"] = is_last_window_bar.astype(int)
    out["window_start_price"] = window_start_price
    out["window_return"] = window_return
    out["drop"] = drop
    return out


def generate_signals(df, window_hour_utc, window_bars, k, H, k2):
    ind = indicators(df, window_hour_utc, window_bars, k, H, k2)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    window_start_price = ind["window_start_price"].to_numpy()
    is_last_window_bar = ind["is_last_window_bar"].to_numpy().astype(bool)
    drop = ind["drop"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        was_flat = not in_position

        if in_position:
            bars_held = i - entry_bar
            if not np.isnan(low[i]) and low[i] <= stop_level:
                exits[i] = True
                in_position = False
            elif not np.isnan(high[i]) and not np.isnan(target) and high[i] >= target:
                exits[i] = True
                in_position = False
            elif bars_held >= H:
                exits[i] = True
                in_position = False

        if was_flat:
            atr_i = atr[i]
            drop_i = drop[i]
            cond = (
                is_last_window_bar[i]
                and not np.isnan(atr_i)
                and atr_i > 0
                and not np.isnan(drop_i)
                and drop_i > k * atr_i
            )
            if cond:
                entries[i] = True
                in_position = True
                entry_bar = i
                target = window_start_price[i]
                stop_level = close[i] - k2 * atr_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits