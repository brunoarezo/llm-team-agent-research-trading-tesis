import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour_fri": (10, 23, "int"),
    "exit_hour_sun": (10, 23, "int"),
    "vol_lookback": (6, 60, "int"),
    "vol_pct_max": (50.0, 99.0, "float"),
    "stop_pct": (2.0, 12.0, "float"),
}


def indicators(df, entry_hour_fri, exit_hour_sun, vol_lookback, vol_pct_max, stop_pct):
    close = df["close"]

    returns = close.pct_change()
    realized_vol = returns.rolling(window=int(vol_lookback)).std()

    # Rolling percentile rank of the current realized vol within the trailing
    # ~180-day window (4h bars -> 180*24/4 = 1080 bars). Causal: rolling.rank
    # only looks backward from the current bar, no future information.
    window_180d = 1080
    min_periods = max(int(vol_lookback) + 5, 30)
    vol_pctile = realized_vol.rolling(
        window=window_180d, min_periods=min_periods
    ).rank(pct=True) * 100.0

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_fri_entry_hour = (weekday == 4) & (hour == int(entry_hour_fri))
    is_sun_exit_hour = (weekday == 6) & (hour == int(exit_hour_sun))

    low_vol_ok = vol_pctile <= float(vol_pct_max)

    raw_entry = is_fri_entry_hour & low_vol_ok

    # Price at the most recent entry bar, carried forward only (no lookahead).
    entry_price = close.where(raw_entry).ffill()
    drawdown_pct = (close - entry_price) / entry_price * 100.0

    out = pd.DataFrame(
        {
            "realized_vol": realized_vol,
            "vol_pctile": vol_pctile,
            "is_fri_entry_hour": is_fri_entry_hour.astype(float),
            "is_sun_exit_hour": is_sun_exit_hour.astype(float),
            "entry_price": entry_price,
            "drawdown_pct": drawdown_pct,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour_fri, exit_hour_sun, vol_lookback, vol_pct_max, stop_pct):
    ind = indicators(
        df,
        entry_hour_fri=entry_hour_fri,
        exit_hour_sun=exit_hour_sun,
        vol_lookback=vol_lookback,
        vol_pct_max=vol_pct_max,
        stop_pct=stop_pct,
    )

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_fri_entry_hour = (weekday == 4) & (hour == int(entry_hour_fri))
    is_sun_exit_hour = (weekday == 6) & (hour == int(exit_hour_sun))

    low_vol_ok = ind["vol_pctile"] <= float(vol_pct_max)

    entries = (is_fri_entry_hour & low_vol_ok).fillna(False)

    stop_triggered = ind["drawdown_pct"] <= -float(stop_pct)
    exits = (is_sun_exit_hour | stop_triggered).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits