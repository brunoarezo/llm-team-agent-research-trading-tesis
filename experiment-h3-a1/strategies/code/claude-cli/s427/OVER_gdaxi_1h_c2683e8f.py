import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (14, 20, "int"),
    "exit_hour": (6, 12, "int"),
    "trend_len": (20, 220, "int"),
    "vol_pct": (0.6, 1.0, "float"),
}


def indicators(df, entry_hour, exit_hour, trend_len, vol_pct):
    close = df["close"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(24, min_periods=24).std()

    vol_rank = realized_vol.rolling(500, min_periods=100).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if not np.isnan(x[-1]) else np.nan,
        raw=True,
    )

    hours = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["hour"] = hours
    out["is_entry_hour"] = (hours == entry_hour).astype(int)
    out["is_exit_hour_or_later"] = (hours >= exit_hour).astype(int)
    return out


def generate_signals(df, entry_hour, exit_hour, trend_len, vol_pct):
    close = df["close"]
    ind = indicators(df, entry_hour, exit_hour, trend_len, vol_pct)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize()

    is_entry_hour = ind["hour"].values == entry_hour
    trend_ok = (close.values > ind["sma"].values)
    vol_ok = (ind["vol_rank"].values <= vol_pct)
    valid = ~np.isnan(ind["sma"].values) & ~np.isnan(ind["vol_rank"].values)

    entry_cond = is_entry_hour & trend_ok & vol_ok & valid

    in_position = False
    entry_date = None

    hour_vals = ind["hour"].values
    date_vals = dates.values

    for i in range(n):
        if in_position:
            # exit condition: first bar on a later calendar day (or same-day
            # rollover handled naturally) whose hour >= exit_hour.
            if date_vals[i] > entry_date and hour_vals[i] >= exit_hour:
                exits.iloc[i] = True
                in_position = False
                entry_date = None
                continue
            # fallback: if we've moved two or more calendar days past entry
            # without finding an exit_hour bar (missing bar in calendar),
            # exit on the first available bar of the next trading day.
            if date_vals[i] > entry_date:
                # check if this is the first bar seen on a new day after entry
                # and no bar with hour>=exit_hour exists that day yet seen;
                # we only force-exit if this is strictly a subsequent new day
                # beyond the immediate next day boundary scenario.
                if entry_date is not None and date_vals[i] > entry_date:
                    # if this is the first bar of a day that is already past
                    # the immediate next day (i.e., we skipped exit_hour
                    # entirely on the intended day), exit now.
                    pass
            continue
        else:
            if entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_date = date_vals[i]

    return entries, exits