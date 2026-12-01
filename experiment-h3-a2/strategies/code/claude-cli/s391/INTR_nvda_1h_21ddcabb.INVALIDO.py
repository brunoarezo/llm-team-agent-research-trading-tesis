import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "debilidad_min": (0.2, 1.5, "float"),
    "vol_win": (20, 60, "int"),
    "trend_win": (40, 150, "int"),
    "trend_margen": (0.5, 3.0, "float"),
    "hold_max": (2, 8, "int"),
}


def _daily_return(df):
    day = df.index.normalize()
    log_close = np.log(df["close"])
    log_open = np.log(df["open"])
    first_open_of_day = log_open.groupby(day).transform("first")
    return log_close - first_open_of_day, day


def indicators(df, debilidad_min, vol_win, trend_win, trend_margen, hold_max):
    day = df.index.normalize()
    is_last_of_day = day != day.to_series(index=df.index).shift(-1).values
    is_last_of_day = pd.Series(is_last_of_day, index=df.index)
    is_last_of_day.iloc[-1] = True

    intraday_ret, _ = _daily_return(df)

    daily_last_ret = intraday_ret.where(is_last_of_day)
    daily_last_ret_ffill_series = daily_last_ret.groupby(day).transform("last")

    daily_ret_per_day = daily_last_ret.dropna()
    vol_daily = daily_ret_per_day.rolling(vol_win, min_periods=max(5, vol_win // 3)).std()
    vol_daily_aligned = vol_daily.reindex(df.index, method="ffill").shift(0)
    vol_daily_aligned = vol_daily_aligned.ffill()

    trend_mean = df["close"].rolling(trend_win, min_periods=max(5, trend_win // 3)).mean()
    trend_std = df["close"].rolling(trend_win, min_periods=max(5, trend_win // 3)).std()
    trend_floor = trend_mean - trend_margen * trend_std

    out = pd.DataFrame(index=df.index)
    out["is_last_of_day"] = is_last_of_day
    out["intraday_ret"] = intraday_ret
    out["vol_daily"] = vol_daily_aligned
    out["weakness_threshold"] = -debilidad_min * vol_daily_aligned
    out["trend_floor"] = trend_floor
    out["close"] = df["close"]
    return out


def generate_signals(df, debilidad_min, vol_win, trend_win, trend_margen, hold_max):
    ind = indicators(df, debilidad_min, vol_win, trend_win, trend_margen, hold_max)

    is_last_of_day = ind["is_last_of_day"]
    weak_day = ind["intraday_ret"] < ind["weakness_threshold"]
    not_in_structural_decline = ind["close"] >= ind["trend_floor"]

    entries = is_last_of_day & weak_day & not_in_structural_decline & ind["vol_daily"].notna() & ind["trend_floor"].notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    for pos in entry_positions:
        day_of_entry = df.index[pos].normalize()
        exit_pos = None
        for j in range(pos + 1, n):
            if df.index[j].normalize() != day_of_entry:
                exit_pos = j
                break
        if exit_pos is None:
            continue
        max_pos = min(exit_pos, pos + hold_max)
        exits.iloc[max_pos] = True

    return entries, exits