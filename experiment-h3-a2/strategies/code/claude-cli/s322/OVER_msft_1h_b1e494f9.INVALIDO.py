import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "dd_k": (0.5, 3.0, "float"),
    "hold_days": (1, 10, "int"),
    "tp_k": (0.5, 3.0, "float"),
}


def _session_last_bar_mask(df):
    # Purely structural (timestamp) grouping: identifies the last 1h bar of
    # each calendar day using only the index, never price values.
    dates = pd.Series(df.index.normalize(), index=df.index)
    day_size = dates.groupby(dates).transform("size")
    day_cumcount = dates.groupby(dates).cumcount()
    is_last_bar = (day_cumcount == (day_size - 1))
    return dates, is_last_bar


def _daily_session_close(df, dates, is_last_bar):
    # A session's close is only realized on its own last bar. Build a
    # compact per-day series using ONLY those realized closes (no
    # broadcasting of a day's final close onto its own earlier bars).
    last_close = df["close"].where(is_last_bar).dropna()
    day_keys = dates.where(is_last_bar).dropna()
    daily_close = last_close.copy()
    daily_close.index = day_keys.values
    daily_close = daily_close[~daily_close.index.duplicated(keep="last")].sort_index()
    return daily_close


def _daily_features(daily_close, vol_n, dd_k):
    daily_return = daily_close.pct_change()
    prev_return = daily_return.shift(1)
    cum2_return = daily_return + prev_return
    vol_std = daily_return.rolling(vol_n, min_periods=vol_n).std()
    sma = daily_close.rolling(vol_n, min_periods=vol_n).mean()
    entry_cond = (
        (prev_return < 0)
        & (daily_return < 0)
        & (cum2_return < -dd_k * vol_std)
        & (daily_close < sma)
    )
    return daily_return, cum2_return, vol_std, sma, entry_cond


def _place_and_ffill(day_series, dates, is_last_bar, index):
    # Place each day's value ONLY on that day's own last bar (the moment it
    # becomes known), leave every other bar NaN, then forward-fill. Before a
    # session closes, this exposes only the PREVIOUS session's realized
    # value -- never the current, still-unfinished session's value.
    placed = pd.Series(np.nan, index=index, dtype="float64")
    day_map = dates.map(day_series)
    placed = placed.where(~is_last_bar, day_map)
    return placed.ffill()


def indicators(df, vol_n, dd_k, hold_days, tp_k):
    dates, is_last_bar = _session_last_bar_mask(df)
    daily_close = _daily_session_close(df, dates, is_last_bar)
    daily_return, cum2_return, vol_std, sma, entry_cond = _daily_features(
        daily_close, vol_n, dd_k
    )

    out = pd.DataFrame(index=df.index)
    out["session_close"] = _place_and_ffill(daily_close, dates, is_last_bar, df.index)
    out["session_return"] = _place_and_ffill(daily_return, dates, is_last_bar, df.index)
    out["sma"] = _place_and_ffill(sma, dates, is_last_bar, df.index)
    out["vol_std"] = _place_and_ffill(vol_std, dates, is_last_bar, df.index)
    out["cum2_return"] = _place_and_ffill(cum2_return, dates, is_last_bar, df.index)
    out["entry_condition"] = _place_and_ffill(
        entry_cond.astype(float), dates, is_last_bar, df.index
    )
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, vol_n, dd_k, hold_days, tp_k):
    dates, is_last_bar = _session_last_bar_mask(df)
    daily_close = _daily_session_close(df, dates, is_last_bar)
    _, _, vol_std, _, entry_cond = _daily_features(daily_close, vol_n, dd_k)
    entry_cond = entry_cond.fillna(False)

    last_bar_idx = df.index[is_last_bar]
    day_keys = dates.loc[last_bar_idx]

    close_arr = daily_close.reindex(day_keys.values).values
    std_arr = vol_std.reindex(day_keys.values).values
    entry_arr = entry_cond.reindex(day_keys.values).fillna(False).values

    n = len(last_bar_idx)
    entry_flags = np.zeros(n, dtype=bool)
    exit_flags = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_std = 0.0
    entry_j = -1

    for j in range(n):
        if in_position:
            days_held = j - entry_j
            c = close_arr[j]
            tp_hit = (not math.isnan(c)) and (c >= entry_price + tp_k * entry_std)
            if days_held >= hold_days or tp_hit:
                exit_flags[j] = True
                in_position = False
                entry_price = np.nan
                entry_std = 0.0
                entry_j = -1
                continue

        if (
            (not in_position)
            and bool(entry_arr[j])
            and not math.isnan(close_arr[j])
        ):
            entry_flags[j] = True
            in_position = True
            entry_price = close_arr[j]
            s = std_arr[j]
            entry_std = s if not math.isnan(s) else 0.0
            entry_j = j

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[last_bar_idx] = entry_flags
    exits.loc[last_bar_idx] = exit_flags

    return entries, exits