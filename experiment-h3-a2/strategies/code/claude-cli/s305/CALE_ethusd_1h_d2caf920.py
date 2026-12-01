import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "hora_salida": (6, 14, "int"),
    "lookback": (4, 24, "int"),
    "vol_cap": (0.8, 3.0, "float"),
    "hold_max": (48, 96, "int"),
}


def indicators(df, hora_entrada, hora_salida, lookback, vol_cap, hold_max):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    ret_lookback = df["close"].pct_change(lookback)

    high_low = df["high"] - df["low"]
    high_close_prev = (df["high"] - df["close"].shift(1)).abs()
    low_close_prev = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    mean_range_lookback = high_low.rolling(lookback, min_periods=lookback).mean()
    vol_ratio = mean_range_lookback / atr24

    is_viernes = pd.Series(dow == 4, index=idx)
    is_sabado = pd.Series(dow == 5, index=idx)
    is_lunes = pd.Series(dow == 0, index=idx)

    entry_day = is_viernes | is_sabado
    entry_hour_ok = pd.Series(hour, index=idx) >= hora_entrada
    exit_hour_ok = pd.Series(hour, index=idx) >= hora_salida

    out = pd.DataFrame(index=idx)
    out["ret_lookback"] = ret_lookback
    out["atr24"] = atr24
    out["mean_range_lookback"] = mean_range_lookback
    out["vol_ratio"] = vol_ratio
    out["entry_day"] = entry_day
    out["entry_hour_ok"] = entry_hour_ok
    out["is_lunes"] = is_lunes
    out["exit_hour_ok"] = exit_hour_ok
    return out


def generate_signals(df, hora_entrada, hora_salida, lookback, vol_cap, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, lookback, vol_cap, hold_max)

    valid = ind["ret_lookback"].notna() & ind["atr24"].notna() & ind["vol_ratio"].notna()

    weakness_ok = ind["ret_lookback"] <= 0
    vol_ok = ind["vol_ratio"] <= vol_cap

    raw_entry = (
        ind["entry_day"]
        & ind["entry_hour_ok"]
        & weakness_ok
        & vol_ok
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_ok_arr = raw_entry.to_numpy()
    is_lunes_arr = ind["is_lunes"].to_numpy()
    exit_hour_ok_arr = ind["exit_hour_ok"].to_numpy()

    for i in range(n):
        if not in_position:
            if entry_ok_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            monday_exit = bool(is_lunes_arr[i]) and bool(exit_hour_ok_arr[i])
            timeout_exit = bars_held >= hold_max
            if monday_exit or timeout_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits