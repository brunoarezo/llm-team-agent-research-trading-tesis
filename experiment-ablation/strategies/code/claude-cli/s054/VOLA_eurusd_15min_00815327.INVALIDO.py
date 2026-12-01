import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "c": (0.2, 0.8, "float"),
    "vol_lookback": (10, 40, "int"),
    "stop_range_mult": (0.2, 1.0, "float"),
    "target_mult": (0.8, 2.5, "float"),
    "exit_hour": (14, 20, "int"),
}

ASIAN_START_HOUR = 0.0
ASIAN_END_HOUR = 7.0
ENTRY_WINDOW_START_HOUR = 7.0
ENTRY_WINDOW_END_HOUR = 11.0


def _base_features(df, c, vol_lookback):
    idx = df.index
    day = pd.Series(idx.floor("D"), index=idx)
    tval = pd.Series(idx.hour + idx.minute / 60.0, index=idx)

    asian_mask = (tval >= ASIAN_START_HOUR) & (tval < ASIAN_END_HOUR)

    raw_high = df["high"].where(asian_mask)
    raw_low = df["low"].where(asian_mask)

    asian_max = raw_high.groupby(day).cummax()
    asian_max = asian_max.groupby(day).ffill()

    asian_min = raw_low.groupby(day).cummin()
    asian_min = asian_min.groupby(day).ffill()

    range_r = asian_max - asian_min

    daily = df.groupby(day).agg(
        d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last")
    )
    daily = daily.dropna()
    prev_close = daily["d_close"].shift(1)
    tr = pd.concat(
        [
            daily["d_high"] - daily["d_low"],
            (daily["d_high"] - prev_close).abs(),
            (daily["d_low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14_daily = tr.rolling(14, min_periods=14).mean().shift(1)
    atr14 = day.map(atr14_daily)

    compression_ratio = range_r / atr14

    tod_code = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    vol_med = df["volume"].groupby(tod_code).transform(
        lambda s: s.shift(1).rolling(int(vol_lookback), min_periods=5).median()
    )
    volume_ratio = df["volume"] / vol_med

    return {
        "day": day,
        "tval": tval,
        "asian_max": asian_max,
        "asian_min": asian_min,
        "range_r": range_r,
        "atr14": atr14,
        "compression_ratio": compression_ratio,
        "vol_med": vol_med,
        "volume_ratio": volume_ratio,
    }


def indicators(df, c, vol_lookback, stop_range_mult, target_mult, exit_hour):
    feats = _base_features(df, c, vol_lookback)

    ref_stop = np.minimum(
        feats["asian_max"] - stop_range_mult * feats["range_r"],
        df["close"] - 1.0 * feats["range_r"],
    )
    ref_target = df["close"] + target_mult * feats["range_r"]

    out = pd.DataFrame(index=df.index)
    out["asian_max"] = feats["asian_max"]
    out["asian_min"] = feats["asian_min"]
    out["range_r"] = feats["range_r"]
    out["atr14"] = feats["atr14"]
    out["compression_ratio"] = feats["compression_ratio"]
    out["volume_median_same_time"] = feats["vol_med"]
    out["volume_ratio"] = feats["volume_ratio"]
    out["ref_stop_level"] = ref_stop
    out["ref_target_level"] = ref_target
    return out


def generate_signals(df, c, vol_lookback, stop_range_mult, target_mult, exit_hour):
    feats = _base_features(df, c, vol_lookback)
    day = feats["day"]
    tval = feats["tval"]
    asian_max = feats["asian_max"]
    range_r = feats["range_r"]
    compression_ratio = feats["compression_ratio"]
    volume_ratio = feats["volume_ratio"]

    in_window = (tval >= ENTRY_WINDOW_START_HOUR) & (tval < ENTRY_WINDOW_END_HOUR)
    compression_ok = compression_ratio < c
    breakout = df["close"] > asian_max
    volume_ok = volume_ratio > 1.0

    raw_signal = (in_window & compression_ok & breakout & volume_ok).fillna(False)

    day_cum = raw_signal.groupby(day).cumsum()
    entries_bool = raw_signal & (day_cum == 1)

    n = len(df)
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    day_arr = day.to_numpy()
    tval_arr = tval.to_numpy()
    asian_max_arr = asian_max.to_numpy()
    range_r_arr = range_r.to_numpy()
    entries_arr = entries_bool.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_day = None
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if in_position:
            is_new_day = day_arr[i] != entry_day
            hit_stop = (not is_new_day) and (low_arr[i] <= stop_level)
            hit_target = (not is_new_day) and (high_arr[i] >= target_level)
            is_time_exit = tval_arr[i] >= float(exit_hour)
            is_last_bar_of_day = (i == n - 1) or (day_arr[i + 1] != day_arr[i])

            if is_new_day or hit_stop or hit_target or is_time_exit or is_last_bar_of_day:
                exits_arr[i] = True
                in_position = False
        else:
            if entries_arr[i] and not math.isnan(range_r_arr[i]):
                in_position = True
                entry_day = day_arr[i]
                entry_price = close_arr[i]
                stop_level = min(
                    asian_max_arr[i] - stop_range_mult * range_r_arr[i],
                    entry_price - 1.0 * range_r_arr[i],
                )
                target_level = entry_price + target_mult * range_r_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits