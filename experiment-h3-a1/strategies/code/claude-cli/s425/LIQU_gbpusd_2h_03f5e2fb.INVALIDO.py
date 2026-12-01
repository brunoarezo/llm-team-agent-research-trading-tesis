import pandas as pd
import numpy as np

PARAM_SPACE = {
    "move_mult": (0.3, 2.0, "float"),
    "activity_pctile": (30, 70, "float"),
    "entry_hour": (14, 22, "int"),
    "hold_bars": (1, 4, "int"),
    "atr_lookback": (20, 250, "int"),
}


def _atr(df, atr_lookback):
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
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()
    return atr


def indicators(df, move_mult, activity_pctile, entry_hour, hold_bars, atr_lookback):
    idx = df.index
    is_friday = idx.dayofweek == 4

    atr = _atr(df, atr_lookback)

    # Week key: ISO year-week so Friday bars within the same week group together.
    iso = idx.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    week_key = pd.Series(week_key.values, index=idx)

    # Friday-only series for cumulative return within the Friday session and cumulative volume.
    friday_week_key = week_key.where(is_friday)

    close = df["close"]
    volume = df["volume"]

    # First close of each Friday session (per week), using only Friday bars, causal.
    first_friday_close = close.where(is_friday).groupby(week_key).transform("first")

    # Cumulative return since first Friday bar of that week, computed only on Friday bars.
    cum_return = (close - first_friday_close) / first_friday_close

    # Cumulative volume since start of Friday session, within week, Friday bars only.
    friday_volume = volume.where(is_friday, 0.0)
    cum_volume = friday_volume.groupby(week_key).cumsum()
    cum_volume = cum_volume.where(is_friday)

    # Historical distribution of Friday "total-so-far" cumulative volume at each bar,
    # compared across the last 26 weeks' Fridays, using only past weeks (causal).
    # For each Friday bar, rank its cum_volume against the same-hour cum_volume
    # of the previous 26 Fridays' weeks (shifted, no lookahead within current week).
    hour = pd.Series(idx.hour, index=idx)

    # Build a per-row percentile rank using only prior weeks' data at matching hour.
    activity_rank = pd.Series(np.nan, index=idx)
    friday_mask = is_friday
    # group by hour-of-day among Friday bars to build comparable history
    df_tmp = pd.DataFrame(
        {"week_key": week_key, "hour": hour, "cum_volume": cum_volume, "is_friday": is_friday},
        index=idx,
    )
    friday_rows = df_tmp[df_tmp["is_friday"]]
    for h in friday_rows["hour"].unique():
        sub = friday_rows[friday_rows["hour"] == h]
        vals = sub["cum_volume"]
        # rolling percentile rank over trailing 26 observations (weeks), excluding current (causal: shift(1))
        pct_rank = vals.rolling(26, min_periods=5).apply(
            lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else np.nan,
            raw=True,
        )
        activity_rank.loc[sub.index] = pct_rank.values

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["cum_volume"] = cum_volume
    out["activity_pctile_rank"] = activity_rank
    out["is_friday"] = is_friday
    out["hour"] = hour
    out["week_key"] = week_key
    return out


def generate_signals(df, move_mult, activity_pctile, entry_hour, hold_bars, atr_lookback):
    ind = indicators(df, move_mult, activity_pctile, entry_hour, hold_bars, atr_lookback)
    idx = df.index

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hour_match = ind["hour"] == entry_hour
    move_condition = ind["cum_return"] < (-move_mult * ind["atr"] / df["close"].shift(1))
    activity_condition = ind["activity_pctile_rank"] < activity_pctile

    entry_mask = (
        ind["is_friday"]
        & hour_match
        & move_condition.fillna(False)
        & activity_condition.fillna(False)
    )
    entries[entry_mask] = True

    # For each entry, exit hold_bars bars after the first bar of the following week.
    entry_positions = np.flatnonzero(entry_mask.to_numpy())
    week_keys = ind["week_key"].to_numpy()
    n = len(idx)

    for pos in entry_positions:
        current_week = week_keys[pos]
        # find first bar belonging to a different (later) week
        exit_pos = None
        j = pos + 1
        while j < n:
            if week_keys[j] != current_week:
                break
            j += 1
        if j < n:
            # j is first bar of next week; advance hold_bars-1 more bars within availability
            target = j + (hold_bars - 1)
            if target < n:
                exit_pos = target
            else:
                exit_pos = n - 1
        else:
            exit_pos = n - 1

        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits