import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hold_bars": (5, 60, "int"),
    "take_pct": (0.01, 0.12, "float"),
    "stop_pct": (0.01, 0.12, "float"),
    "atr_mult": (1.0, 3.0, "float"),
    "atr_lookback_weeks": (8, 40, "int"),
}


def _weekly_features(df, atr_lookback_weeks):
    """
    Builds, for every bar, the Friday-return / weekly-ATR / ATR-ratio of the
    LAST FULLY COMPLETED WEEK BEFORE the bar's own week starts.

    Mechanics that keep this leak-free:
    1) Per-week aggregates (week_atr, thu_close, fri_close, friday_return,
       week_atr_ma) are computed with a groupby over bars that all lie
       inside that same week -> nothing from a later week is used.
    2) The whole per-week table is then shifted by ONE ROW (one week), so
       the row attached to week w actually holds information measured
       during week w-1.
    3) That shifted table is mapped back onto every bar via its own
       week_id. A bar in week w therefore only ever reads data from
       week w-1, which finished strictly before week w's first bar -
       true for every bar in week w, including its very first one.
    """
    prev_close = df["close"].shift(1)  # backward-looking only
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr = tr.fillna(df["high"] - df["low"])

    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id = pd.Series(week_id.values, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)  # Mon=0 ... Sun=6

    work = pd.DataFrame(
        {"close": df["close"].values, "tr": tr.values, "weekday": weekday.values},
        index=df.index,
    )
    work["week_id"] = week_id.values

    # --- per-week aggregates, each built only from bars inside that week ---
    week_atr = work.groupby("week_id")["tr"].mean()
    thu_close = work.loc[work["weekday"] == 3].groupby("week_id")["close"].last()
    fri_close = work.loc[work["weekday"] == 4].groupby("week_id")["close"].last()

    weekly = pd.DataFrame(index=week_atr.index.sort_values())
    weekly["week_atr"] = week_atr
    weekly["thu_close"] = thu_close
    weekly["fri_close"] = fri_close
    weekly["friday_return"] = weekly["fri_close"] / weekly["thu_close"] - 1.0

    # Baseline volatility uses only weeks strictly BEFORE the current one
    # (shift(1) on the weekly series before the rolling window).
    min_p = max(4, atr_lookback_weeks // 2)
    weekly["week_atr_ma"] = (
        weekly["week_atr"].shift(1).rolling(atr_lookback_weeks, min_periods=min_p).mean()
    )
    weekly["atr_ratio"] = weekly["week_atr"] / weekly["week_atr_ma"]

    # Shift the whole weekly table by one week: row w now carries week w-1's
    # (fully known) numbers -> safe to expose to every bar of week w.
    prev_week = weekly.shift(1)

    friday_return = week_id.map(prev_week["friday_return"])
    week_atr_prev = week_id.map(prev_week["week_atr"])
    week_atr_ma = week_id.map(prev_week["week_atr_ma"])
    atr_ratio = week_id.map(prev_week["atr_ratio"])

    first_of_week = (week_id != week_id.shift(1)) & week_id.shift(1).notna()

    return (
        pd.Series(tr.values, index=df.index, name="true_range"),
        pd.Series(friday_return.values, index=df.index, name="friday_return"),
        pd.Series(week_atr_prev.values, index=df.index, name="week_atr"),
        pd.Series(week_atr_ma.values, index=df.index, name="week_atr_ma"),
        pd.Series(atr_ratio.values, index=df.index, name="atr_ratio"),
        pd.Series(first_of_week.values, index=df.index, name="first_of_week"),
    )


def indicators(df, hold_bars, take_pct, stop_pct, atr_mult, atr_lookback_weeks):
    true_range, friday_return, week_atr, week_atr_ma, atr_ratio, first_of_week = (
        _weekly_features(df, atr_lookback_weeks)
    )
    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["friday_return"] = friday_return
    out["week_atr"] = week_atr
    out["week_atr_ma"] = week_atr_ma
    out["atr_ratio"] = atr_ratio
    out["first_of_week"] = first_of_week.astype(float)
    return out


def generate_signals(df, hold_bars, take_pct, stop_pct, atr_mult, atr_lookback_weeks):
    ind = indicators(df, hold_bars, take_pct, stop_pct, atr_mult, atr_lookback_weeks)

    first_of_week = ind["first_of_week"] > 0.5
    weak_friday = ind["friday_return"] < 0
    calm_week = ind["atr_ratio"] <= atr_mult
    valid = ind["friday_return"].notna() & ind["atr_ratio"].notna()

    setup = (first_of_week & weak_friday & calm_week & valid).values
    close = df["close"].values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            ret = close[i] / entry_price - 1.0
            if bars_in_pos >= hold_bars or ret >= take_pct or ret <= -stop_pct:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0

        if not in_pos and setup[i]:
            entries_arr[i] = True
            in_pos = True
            entry_price = close[i]
            bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits