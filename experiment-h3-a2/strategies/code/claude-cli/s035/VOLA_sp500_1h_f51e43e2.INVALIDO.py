import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h": (0.4, 2.4, "float"),
    "vol_lookback": (100, 400, "int"),
    "trend_mult": (1.5, 5.0, "float"),
    "stop_mult": (0.5, 3.0, "float"),
    "max_hold_bars": (24, 96, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return pd.Series(iso["year"].astype(int).values * 100 + iso["week"].astype(int).values, index=index)


def indicators(df, h, vol_lookback, trend_mult, stop_mult, max_hold_bars):
    close = df["close"]
    open_ = df["open"]

    close_prev = close.shift(1)
    log_ret = np.log(close / close_prev)

    # Volatilidad de referencia calculada SOLO con información anterior a la barra actual.
    weekly_vol = log_ret.rolling(int(vol_lookback)).std().shift(1)

    # Hueco (log) entre la apertura actual y el cierre de la barra anterior.
    gap = np.log(open_ / close_prev)
    gap_price = close_prev - open_

    week_id = _week_id(df.index)
    is_first_bar_week = (week_id != week_id.shift(1)).fillna(False)
    if len(is_first_bar_week) > 0:
        is_first_bar_week.iloc[0] = False

    ma200_prev = close.rolling(200).mean().shift(1)
    trend_broken = close_prev < ma200_prev
    big_gap = gap.abs() > (trend_mult * weekly_vol)
    exclusion = (trend_broken & big_gap).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["weekly_vol"] = weekly_vol
    out["gap"] = gap
    out["gap_price"] = gap_price
    out["is_first_bar_week"] = is_first_bar_week.astype(float)
    out["close_prev"] = close_prev
    out["ma200_prev"] = ma200_prev
    out["exclusion"] = exclusion.astype(float)
    out["gap_threshold"] = -h * weekly_vol
    out["stop_distance_price"] = stop_mult * gap_price.abs()
    out["max_hold_bars"] = float(max_hold_bars)
    return out


def generate_signals(df, h, vol_lookback, trend_mult, stop_mult, max_hold_bars):
    ind = indicators(df, h, vol_lookback, trend_mult, stop_mult, max_hold_bars)

    open_ = df["open"].values
    low = df["low"].values
    close = df["close"].values

    gap = ind["gap"].values
    weekly_vol = ind["weekly_vol"].values
    gap_price = ind["gap_price"].values
    is_first_bar_week = ind["is_first_bar_week"].values.astype(bool)
    close_prev = ind["close_prev"].values
    exclusion = ind["exclusion"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_level = np.nan
    stop_level = np.nan
    bars_in_trade = 0
    max_hold = int(max_hold_bars)

    for i in range(n):
        if not in_position:
            if (
                is_first_bar_week[i]
                and not np.isnan(weekly_vol[i])
                and not np.isnan(gap[i])
                and gap[i] < -h * weekly_vol[i]
                and not exclusion[i]
            ):
                entries[i] = True
                in_position = True
                target_level = close_prev[i]
                entry_price = open_[i]
                stop_level = entry_price - stop_mult * abs(gap_price[i])
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_target = close[i] >= target_level
            hit_stop = low[i] <= stop_level
            hit_time = bars_in_trade >= max_hold
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                target_level = np.nan
                stop_level = np.nan
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s