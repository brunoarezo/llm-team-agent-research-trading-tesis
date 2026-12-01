import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_n": (15, 45, "int"),
    "down_thr": (0.3, 2.5, "float"),
    "vol_n": (20, 120, "int"),
    "trend_n": (10, 80, "int"),
    "hold_bars": (0, 6, "int"),
}


def indicators(df, week_n, down_thr, vol_n, trend_n, hold_bars):
    close = df["close"]

    week_ret = close.pct_change(week_n)
    vol_week = week_ret.rolling(vol_n).std()
    trend_ma = close.rolling(trend_n).mean()
    z_score = week_ret / vol_week

    out = pd.DataFrame(
        {
            "week_ret": week_ret,
            "vol_week": vol_week,
            "trend_ma": trend_ma,
            "z_score": z_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_n, down_thr, vol_n, trend_n, hold_bars):
    ind = indicators(df, week_n, down_thr, vol_n, trend_n, hold_bars)
    close = df["close"]

    idx = df.index
    dow = idx.dayofweek
    next_slot_dow = (idx + pd.Timedelta(hours=4)).dayofweek

    last_friday_bar = pd.Series((dow == 4) & (next_slot_dow != 4), index=idx)

    down_week = ind["week_ret"] < 0
    magnitude_ok = ind["week_ret"].abs() > (down_thr * ind["vol_week"])
    trend_ok = close > ind["trend_ma"]

    entries = last_friday_bar & down_week & magnitude_ok & trend_ok
    entries = entries.fillna(False).astype(bool)

    shift_amount = int(hold_bars) + 1
    exits = entries.shift(shift_amount, fill_value=False).astype(bool)

    return entries, exits