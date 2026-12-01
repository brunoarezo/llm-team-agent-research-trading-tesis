import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_lookback": (5, 40, "int"),
    "act_ratio": (1.0, 2.0, "float"),
    "vol_pct": (60, 100, "int"),
    "hold_bars": (1, 3, "int"),
}


def _day_key(df):
    # Calendar day each bar belongs to. Uses only this bar's own timestamp.
    return pd.Series(df.index.normalize(), index=df.index)


def _is_last_bar_of_day(df):
    """
    Flags the last 2h bar of each trading day WITHOUT ever consulting a bar
    that hasn't happened yet. We track each bar's running rank within its own
    day (uses only past+current data for that day) and compare it against
    the number of bars the PREVIOUS completed day ended up having (a fact
    only available once that earlier day is fully over, i.e. strictly
    historical). Once today's rank reaches that historical reference, the
    bar is treated as the session's last bar.
    """
    day = _day_key(df)
    bar_rank = day.groupby(day).cumcount() + 1  # 1,2,3,... within each day

    day_bar_count = bar_rank.groupby(day).transform("max")
    counts_by_day = day_bar_count.groupby(day).first()  # one value per calendar day
    counts_by_day_lagged = counts_by_day.shift(1)        # only earlier, already-closed days
    expected_len = day.map(counts_by_day_lagged)
    # First day in the whole history has no prior reference: never flag it as
    # "last bar" rather than guess using same-day (future) information.
    expected_len = expected_len.fillna(np.inf)

    return (bar_rank >= expected_len).astype(bool)


def indicators(df, act_lookback, act_ratio, vol_pct, hold_bars):
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    day = _day_key(df)

    is_last_bar = _is_last_bar_of_day(df)

    # Activity proxy: tick/trade volume summed across the full trading day.
    # At the day's last bar this sum equals the day's true total, since by
    # then every bar of that day has already printed (no future peek).
    daily_activity_running = volume.groupby(day).cumsum()
    daily_activity_total = volume.groupby(day).transform("sum")

    # One row per calendar day carrying that day's total activity.
    activity_by_day = daily_activity_total.groupby(day).first()
    # Average activity over the act_lookback PRIOR completed days (today excluded).
    activity_avg_by_day = (
        activity_by_day.shift(1)
        .rolling(act_lookback, min_periods=max(2, act_lookback // 2))
        .mean()
    )

    activity_today = day.map(activity_by_day)
    activity_avg = day.map(activity_avg_by_day)
    activity_ratio = activity_today / activity_avg

    # Realized volatility over the trailing 40 bars, and its percentile rank
    # within the trailing 250-bar window. Both windows look only backward.
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(40).std()

    def _pct_rank(window):
        w = window[~np.isnan(window)]
        if len(w) == 0:
            return np.nan
        current = w[-1]
        return 100.0 * (w <= current).mean()

    vol_percentile = realized_vol.rolling(250, min_periods=40).apply(_pct_rank, raw=True)

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["daily_activity_running"] = daily_activity_running
    out["activity_today"] = activity_today
    out["activity_avg_lookback"] = activity_avg
    out["activity_ratio"] = activity_ratio
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df, act_lookback, act_ratio, vol_pct, hold_bars):
    ind = indicators(df, act_lookback, act_ratio, vol_pct, hold_bars)

    is_last_bar = ind["is_last_bar"] >= 0.5
    active_day = ind["activity_ratio"] > act_ratio
    calm_vol = ind["vol_percentile"] <= vol_pct

    entries = (is_last_bar & active_day & calm_vol).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    for i in entry_idx:
        # Bar i+1 is the open of the following session; hold_bars bars after
        # that opening is bar i + hold_bars.
        j = i + hold_bars
        if j < n:
            exit_arr[j] = True
    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits