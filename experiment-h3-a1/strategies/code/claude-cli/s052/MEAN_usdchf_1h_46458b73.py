import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_sessions": (10, 40, "int"),
    "entry_z": (0.5, 2.5, "float"),
    "max_range_atr_mult": (1.0, 3.5, "float"),
    "stop_atr_mult": (0.8, 2.5, "float"),
    "hold_hours": (3, 10, "int"),
}


def _hourly_atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, lookback_sessions, entry_z, max_range_atr_mult, stop_atr_mult, hold_hours):
    idx = df.index
    hours = idx.hour

    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_3h = close - close.shift(3)
    bar_range = high - low
    atr20 = _hourly_atr(df, 20)

    is_target_hour = pd.Series(hours == 22, index=idx)

    ret_3h_at_hour = ret_3h.where(is_target_hour)
    ret_3h_ffill = ret_3h_at_hour.ffill()
    same_hour_hist = ret_3h_at_hour.copy()

    hourly_std = pd.Series(np.nan, index=idx)
    vals = same_hour_hist.dropna()
    std_map = vals.rolling(lookback_sessions, min_periods=max(5, lookback_sessions // 2)).std()
    hourly_std.loc[std_map.index] = std_map

    hourly_std_ffill = hourly_std.ffill()

    z_score = ret_3h / hourly_std_ffill.replace(0, np.nan)

    mean_prev_3h = close.shift(3).rolling(3, min_periods=3).mean()

    out = pd.DataFrame(
        {
            "ret_3h": ret_3h,
            "bar_range": bar_range,
            "atr20": atr20,
            "z_score": z_score,
            "hourly_std": hourly_std_ffill,
            "mean_prev_3h": mean_prev_3h,
            "is_target_hour": is_target_hour,
        },
        index=idx,
    )
    return out


def generate_signals(df, lookback_sessions, entry_z, max_range_atr_mult, stop_atr_mult, hold_hours):
    ind = indicators(df, lookback_sessions, entry_z, max_range_atr_mult, stop_atr_mult, hold_hours)
    idx = df.index
    hours = idx.hour

    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_hour_mask = pd.Series(hours == 22, index=idx)

    range_ok = ind["bar_range"] <= (max_range_atr_mult * ind["atr20"])
    z_ok = ind["z_score"] < -entry_z

    entries = entry_hour_mask & z_ok & range_ok & ind["atr20"].notna() & ind["hourly_std"].notna()
    entries = entries.fillna(False)

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr20"].where(entries).ffill()
    entry_mean_prev_3h = ind["mean_prev_3h"].where(entries).ffill()

    bars_since_entry = pd.Series(0, index=idx)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=idx)

    if len(entry_positions) > 0:
        n = len(idx)
        pos_array = np.arange(n)
        last_entry_pos = pd.Series(np.nan, index=idx)
        last_entry_pos_vals = np.full(n, np.nan)
        current = np.nan
        entry_pos_set = set(entry_positions.tolist())
        for i in range(n):
            if i in entry_pos_set:
                current = i
            last_entry_pos_vals[i] = current
        last_entry_pos = pd.Series(last_entry_pos_vals, index=idx)

        bars_elapsed = pos_array - last_entry_pos.to_numpy()
        bars_elapsed_series = pd.Series(bars_elapsed, index=idx)

        time_exit = bars_elapsed_series >= hold_hours

        recovered_mean = close >= entry_mean_prev_3h

        stop_level = entry_price - (stop_atr_mult * entry_atr)
        stop_hit = low <= stop_level

        has_active_entry = last_entry_pos.notna() & (bars_elapsed_series >= 1)

        exits = has_active_entry & (time_exit | recovered_mean.fillna(False) | stop_hit.fillna(False))
        exits = exits.fillna(False)

    return entries, exits