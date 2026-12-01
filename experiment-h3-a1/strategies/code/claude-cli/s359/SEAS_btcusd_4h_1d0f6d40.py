import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_sigma": (0.5, 3.0, "float"),
    "stop_sigma": (1.0, 4.0, "float"),
    "vol_lookback": (60, 300, "int"),
    "hold_bars": (4, 24, "int"),
}


def _weekend_drop_zscore(df, vol_lookback):
    close = df["close"]
    ret_4h = close.pct_change()
    vol = ret_4h.rolling(vol_lookback, min_periods=vol_lookback).std()

    idx = df.index
    is_saturday = idx.dayofweek == 5
    is_sunday = idx.dayofweek == 6
    is_weekend = is_saturday | is_sunday
    is_weekend = pd.Series(is_weekend, index=idx)

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    friday_last_close = pd.Series(np.where(is_friday, close, np.nan), index=idx)
    friday_last_close = friday_last_close.ffill()

    cum_ret_since_friday = close / friday_last_close - 1.0
    cum_ret_since_friday = cum_ret_since_friday.where(is_weekend, np.nan)

    drop_z = cum_ret_since_friday / vol.replace(0, np.nan)

    return is_weekend, cum_ret_since_friday, vol, drop_z


def indicators(df, drop_sigma, stop_sigma, vol_lookback, hold_bars):
    is_weekend, cum_ret_since_friday, vol, drop_z = _weekend_drop_zscore(df, vol_lookback)

    out = pd.DataFrame(index=df.index)
    out["is_weekend"] = is_weekend.astype(float)
    out["cum_ret_since_friday"] = cum_ret_since_friday
    out["vol_4h"] = vol
    out["drop_zscore"] = drop_z
    out["drop_threshold"] = -float(drop_sigma)
    out["stop_threshold"] = -float(stop_sigma)
    return out


def generate_signals(df, drop_sigma, stop_sigma, vol_lookback, hold_bars):
    idx = df.index
    close = df["close"]

    is_weekend, cum_ret_since_friday, vol, drop_z = _weekend_drop_zscore(df, vol_lookback)

    entries = (is_weekend & (drop_z < -float(drop_sigma))).fillna(False)

    is_monday = pd.Series(idx.dayofweek == 0, index=idx)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    vol_arr = vol.to_numpy()
    is_monday_arr = is_monday.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_vol = np.nan
    bars_since_entry = 0
    monday_entry_seen = False

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            cur_ret = close_arr[i] / entry_price - 1.0

            stop_hit = (
                not np.isnan(entry_vol)
                and entry_vol > 0
                and cur_ret < (-float(stop_sigma) * entry_vol)
            )

            monday_exit = False
            if is_monday_arr[i]:
                if not monday_entry_seen:
                    monday_entry_seen = True
                monday_exit = True

            time_exit = bars_since_entry >= int(hold_bars)

            if monday_exit or time_exit or stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_vol = np.nan
                bars_since_entry = 0
                monday_entry_seen = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_vol = vol_arr[i]
            bars_since_entry = 0
            monday_entry_seen = False

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits