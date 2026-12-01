import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_in": (1, 2, "int"),
    "ma_len": (20, 80, "int"),
    "k": (1.2, 3.0, "float"),
    "range_lookback": (10, 30, "int"),
    "hold_bars": (6, 20, "int"),
}


def indicators(df, d_in, ma_len, k, range_lookback, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    day_key = df.index.normalize()
    day_high = high.groupby(day_key).cummax()
    day_low = low.groupby(day_key).cummin()
    day_range = (day_high - day_low) / close

    # valor de rango del dia al cierre de cada barra (ya completado hasta esa barra)
    last_range_of_day = day_range.groupby(day_key).transform("last")
    day_change = day_key.to_series(index=df.index).ne(day_key.to_series(index=df.index).shift(1))
    prev_day_final_range = last_range_of_day.where(day_change).ffill().shift(1)
    prev_day_final_range = prev_day_final_range.where(day_change)
    prev_day_final_range = prev_day_final_range.ffill()

    median_range_20 = prev_day_final_range.where(day_change).ffill()
    median_range_20_series = prev_day_final_range[day_change].rolling(
        range_lookback, min_periods=range_lookback
    ).median()
    median_range_full = median_range_20_series.reindex(df.index).ffill()

    prev_day_close = close.where(day_change).ffill().shift(1)
    prev_day_close = prev_day_close.where(day_change).ffill()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_first_bar_of_day = day_change

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["prev_day_range"] = prev_day_final_range
    out["median_range_20"] = median_range_full
    out["prev_day_close"] = prev_day_close
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["day_key"] = day_key
    return out


def generate_signals(df, d_in, ma_len, k, range_lookback, hold_bars):
    ind = indicators(df, d_in, ma_len, k, range_lookback, hold_bars)
    close = df["close"]
    n = len(df)

    cond_weekday = ind["weekday"] == d_in
    cond_first_bar = ind["is_first_bar_of_day"]
    cond_trend = ind["prev_day_close"] > ind["ma"]
    cond_range = ind["prev_day_range"] <= (k * ind["median_range_20"])

    entries_raw = (
        cond_weekday
        & cond_first_bar
        & cond_trend
        & cond_range
        & ind["prev_day_close"].notna()
        & ind["ma"].notna()
        & ind["median_range_20"].notna()
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries_raw.values)[0]

    in_position = False
    exit_pos = -1
    entry_day_low = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    close_vals = close.values
    day_key_vals = ind["day_key"].values

    i = 0
    while i < n:
        if not in_position and entries_raw.values[i]:
            entries_arr[i] = True
            in_position = True
            exit_pos = min(i + hold_bars, n - 1)
            entry_day = day_key_vals[i]
            same_day_mask = day_key_vals == entry_day
            entry_day_lows = df["low"].values[same_day_mask]
            entry_day_low = entry_day_lows.min() if len(entry_day_lows) > 0 else np.nan
            i += 1
            continue

        if in_position:
            if close_vals[i] < entry_day_low:
                exits_arr[i] = True
                in_position = False
            elif i >= exit_pos:
                exits_arr[i] = True
                in_position = False
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits