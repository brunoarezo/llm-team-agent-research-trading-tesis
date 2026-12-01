import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_open_hour": (10, 17, "int"),
    "us_close_hour": (18, 23, "int"),
    "overnight_ret_max": (-2.0, 0.0, "float"),
    "stop_atr_mult": (1.0, 99.0, "float"),
}


def indicators(df, us_open_hour, us_close_hour, overnight_ret_max, stop_atr_mult):
    hours = df.index.hour
    day = df.index.normalize()

    prev_close_at_close_hour = pd.Series(np.where(hours == us_close_hour, df["close"], np.nan), index=df.index)
    prev_close_at_close_hour = prev_close_at_close_hour.groupby(day).ffill()
    prev_close_at_close_hour = prev_close_at_close_hour.groupby(day).transform(lambda s: s.ffill())
    prev_close_level = prev_close_at_close_hour.shift(1).ffill()

    overnight_ret = (df["close"] / prev_close_level - 1.0) * 100.0

    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - df["close"].shift(1)).abs()
    low_pc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["overnight_ret"] = overnight_ret
    out["atr"] = atr
    out["hour"] = hours
    return out


def generate_signals(df, us_open_hour, us_close_hour, overnight_ret_max, stop_atr_mult):
    ind = indicators(df, us_open_hour, us_close_hour, overnight_ret_max, stop_atr_mult)
    hours = df.index.hour
    day = df.index.normalize()

    is_open_bar = hours == us_open_hour
    overnight_cond = ind["overnight_ret"] <= overnight_ret_max

    entries = (is_open_bar & overnight_cond).fillna(False)

    is_close_bar = hours == us_close_hour

    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=df.index)
    entry_price = entry_price.groupby(day).ffill()

    entry_atr = pd.Series(np.where(entries, ind["atr"], np.nan), index=df.index)
    entry_atr = entry_atr.groupby(day).ffill()

    in_position_day = entry_price.notna()

    stop_level = entry_price - stop_atr_mult * entry_atr
    stop_hit = in_position_day & (df["close"] <= stop_level)

    time_exit = in_position_day & is_close_bar

    exits = (stop_hit | time_exit).fillna(False)

    entries = entries & ~exits

    return entries.astype(bool), exits.astype(bool)