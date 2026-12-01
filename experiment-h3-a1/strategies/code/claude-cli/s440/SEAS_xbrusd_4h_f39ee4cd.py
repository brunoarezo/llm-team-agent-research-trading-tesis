import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour_utc": (0, 20, "int"),
    "friday_drop": (0.0, 0.02, "float"),
    "hold_bars": (0, 6, "int"),
    "take_pct": (0.005, 0.05, "float"),
}


def indicators(df, entry_hour_utc, friday_drop, hold_bars, take_pct):
    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    day_key = idx.normalize()

    # Open of the current trading day, known as soon as the day's first bar
    # has printed -> no lookahead.
    day_open = df.groupby(day_key)["open"].transform("first")

    # Relative move of the current (Friday) session so far: current close
    # vs that day's own open, using only past/current information.
    friday_ret = (df["close"] - day_open) / day_open

    # Gap between consecutive bars, in hours. A gap bigger than one day
    # marks the weekend (no trading over Sat/Sun), i.e. the bar right
    # after the gap is the first bar of the new trading week.
    ts = pd.Series(idx, index=idx)
    gap_hours = ts.diff().dt.total_seconds() / 3600.0
    gap_hours = gap_hours.fillna(0.0)
    week_open_mask = gap_hours > 24.0

    # Candidate Friday entry bars: Friday session, at/after entry_hour_utc,
    # with the session already down by at least friday_drop from its own
    # open (flattening pressure, not a strong Friday trend).
    friday_mask = weekday == 4
    entry_raw = friday_mask & (hour >= entry_hour_utc) & (friday_ret <= -friday_drop)

    # Price at the most recent qualifying Friday entry, carried forward
    # only using past values (ffill never looks ahead).
    entry_price = df["close"].where(entry_raw).ffill()

    # Return realised over the weekend gap, measured at the first bar of
    # the new trading week, relative to the last recorded entry price.
    gap_ret = (df["close"] - entry_price) / entry_price

    # Bars elapsed since the most recent "new week open" bar (0 at that
    # bar itself), reset at every new weekend gap.
    week_group_id = week_open_mask.cumsum()
    bars_since_week_open = pd.Series(
        np.arange(len(df)), index=idx
    ).groupby(week_group_id).transform(lambda s: s - s.iloc[0])

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "friday_ret": friday_ret,
            "gap_hours": gap_hours,
            "entry_price": entry_price,
            "gap_ret": gap_ret,
            "bars_since_week_open": bars_since_week_open.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, entry_hour_utc, friday_drop, hold_bars, take_pct):
    ind = indicators(df, entry_hour_utc, friday_drop, hold_bars, take_pct)

    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    friday_mask = weekday == 4
    entries = friday_mask & (hour >= entry_hour_utc) & (ind["friday_ret"] <= -friday_drop)
    entries = entries.fillna(False)

    ts = pd.Series(idx, index=idx)
    gap_hours = ts.diff().dt.total_seconds() / 3600.0
    gap_hours = gap_hours.fillna(0.0)
    week_open_mask = gap_hours > 24.0

    immediate_exit = week_open_mask & (ind["gap_ret"] > take_pct)

    week_group_id = week_open_mask.cumsum()
    scheduled_exit = (week_group_id > 0) & (ind["bars_since_week_open"] == hold_bars)

    exits = (immediate_exit | scheduled_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits