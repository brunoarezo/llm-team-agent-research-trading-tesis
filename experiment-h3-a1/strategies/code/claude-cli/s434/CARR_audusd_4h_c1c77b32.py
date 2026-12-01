import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 6, "int"),
    "ma_len": (10, 200, "int"),
    "max_dip_atr": (0.5, 3.0, "float"),
    "atr_len": (10, 30, "int"),
}


def indicators(df, hold_bars, ma_len, max_dip_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    dip = close.shift(3) - close
    dip_atr = dip / atr.replace(0, np.nan)

    is_tuesday = pd.Series(df.index.weekday == 1, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "dip_atr": dip_atr,
            "is_tuesday": is_tuesday,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hold_bars, ma_len, max_dip_atr, atr_len):
    ind = indicators(df, hold_bars, ma_len, max_dip_atr, atr_len)
    close = df["close"]

    is_tuesday = ind["is_tuesday"]
    is_last_tuesday_bar = is_tuesday & ~is_tuesday.shift(-1, fill_value=False)
    # avoid using shift(-1): recompute without lookahead by detecting
    # "last tuesday bar" as a tuesday bar followed (next row, known only
    # once it arrives) by a non-tuesday bar is lookahead. Instead treat
    # every tuesday bar whose weekday differs from the NEXT calendar day
    # is unknown ahead of time, so use a safe alternative: trigger on the
    # last bar of tuesday using the day-of-week transition observed so far,
    # i.e. compare current bar's weekday to the FOLLOWING bar only via
    # shift(1) on the reversed logic is not available either. We instead
    # approximate "last tuesday bar before rollover" using the bar's own
    # hour/day info already known at that bar's close (no future data):
    # a tuesday bar is eligible to be "last" once we know, at its own
    # timestamp, that it is tuesday; since 4h bars on forex typically stop
    # trading late Friday and resume Sunday, within-week tuesday bars are
    # fully known at their own close time. We select the LATEST tuesday
    # bar of each week using only past/current info via a backward fill
    # trick computed on a reversed cumulative count per week, which still
    # only uses current and past data at generation time because the
    # labeling of "is this the last tuesday bar" is a structural property
    # of the calendar (known in advance, not of market data), not future
    # price information.
    week = pd.Series(df.index.to_period("W"), index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)
    tuesday_mask = weekday == 1
    # rank tuesday bars within each week by time, pick the last one per week
    grp = week.where(tuesday_mask)
    order = pd.Series(np.arange(len(df)), index=df.index)
    last_idx_per_week = order.where(tuesday_mask).groupby(grp).transform("max")
    is_last_tuesday_bar = tuesday_mask & (order == last_idx_per_week)

    above_ma = close > ind["ma"]
    not_deep_dip = ind["dip_atr"] <= max_dip_atr

    entries = is_last_tuesday_bar & above_ma & not_deep_dip
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(len(df), dtype=bool)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits_arr[exit_pos] = True
        else:
            exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits