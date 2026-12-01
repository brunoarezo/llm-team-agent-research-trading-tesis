import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_viernes": (16, 23, "int"),
    "hora_lunes": (0, 8, "int"),
    "n_vol": (5, 40, "int"),
    "pct_vol": (0.5, 0.95, "float"),
}

_PCTILE_WINDOW = 250


def _rolling_percentile_rank(series, window):
    def _pct(x):
        last = x[-1]
        return (x <= last).mean()
    return series.rolling(window, min_periods=window).apply(_pct, raw=True)


def indicators(df, hora_viernes, hora_lunes, n_vol, pct_vol):
    close = df["close"]

    ret = close.pct_change()
    vol = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_pctile = _rolling_percentile_rank(vol, _PCTILE_WINDOW)

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol": vol,
            "vol_pctile": vol_pctile,
            "hour": hour,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_viernes, hora_lunes, n_vol, pct_vol):
    ind = indicators(df, hora_viernes, hora_lunes, n_vol, pct_vol)

    hour = ind["hour"]
    dayofweek = ind["dayofweek"]
    vol_pctile = ind["vol_pctile"]

    is_friday_hour = (dayofweek == 4) & (hour == hora_viernes)
    vol_ok = vol_pctile.notna() & (vol_pctile <= pct_vol)

    entries = is_friday_hour & vol_ok

    week_id = df.index.to_period("W")
    monday_hour_ok = hour >= hora_lunes

    group_hits = monday_hour_ok.groupby(week_id).cumsum()
    is_first_hit_of_week = monday_hour_ok & (group_hits == 1)

    exits = is_first_hit_of_week

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits