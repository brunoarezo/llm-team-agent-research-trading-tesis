import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 100, "int"),
    "exit_ma_len": (3, 25, "int"),
    "act_len": (15, 120, "int"),
    "act_entry": (0.7, 1.5, "float"),
    "act_exit": (0.4, 1.0, "float"),
}


def indicators(df, ma_len, exit_ma_len, act_len, act_entry, act_exit):
    close = df["close"]
    volume = df["volume"]

    trend_ma = close.rolling(ma_len).mean()
    trend_ma_lag = trend_ma.shift(max(ma_len // 4, 1))
    trend_slope_up = trend_ma > trend_ma_lag

    exit_ma = close.rolling(exit_ma_len).mean()

    act_mean = volume.rolling(act_len).mean()
    activity = volume / act_mean

    activity_exit_avg = activity.rolling(exit_ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_ma_lag"] = trend_ma_lag
    out["trend_slope_up"] = trend_slope_up
    out["exit_ma"] = exit_ma
    out["activity"] = activity
    out["activity_exit_avg"] = activity_exit_avg
    out["act_entry_level"] = act_entry
    out["act_exit_level"] = act_exit
    return out


def generate_signals(df, ma_len, exit_ma_len, act_len, act_entry, act_exit):
    ind = indicators(df, ma_len, exit_ma_len, act_len, act_entry, act_exit)
    close = df["close"]

    trend_ok = close > ind["trend_ma"]
    slope_ok = ind["trend_slope_up"]
    activity_ok = ind["activity"] > act_entry

    entries = trend_ok & slope_ok & activity_ok
    entries = entries.fillna(False)

    price_turn_exit = close < ind["exit_ma"]
    activity_dry_exit = ind["activity_exit_avg"] < act_exit

    exits = price_turn_exit | activity_dry_exit
    exits = exits.fillna(False)

    return entries, exits