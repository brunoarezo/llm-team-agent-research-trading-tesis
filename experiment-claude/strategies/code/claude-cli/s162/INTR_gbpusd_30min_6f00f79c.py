import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (6, 9, "int"),
    "hora_entrada": (11, 15, "int"),
    "umbral_d": (0.0005, 0.0060, "float"),
    "vol_n": (5, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def _session_features(df, hora_inicio, hora_entrada):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute
    dates = idx.normalize()

    is_open_bar = (hours == hora_inicio) & (minutes == 0)
    open_close_raw = df["close"].where(is_open_bar)
    session_open = open_close_raw.groupby(dates).ffill()

    in_window = (hours >= hora_inicio) & (hours < hora_entrada)
    vol_masked = df["volume"].where(in_window, 0.0)
    vol_morning = vol_masked.groupby(dates).cumsum()

    return dates, session_open, vol_morning, in_window


def indicators(df, hora_inicio, hora_entrada, umbral_d, vol_n, hold_bars):
    dates, session_open, vol_morning, in_window = _session_features(df, hora_inicio, hora_entrada)

    close = df["close"]
    raw_d = close / session_open - 1.0
    d_prev = raw_d.shift(1)

    day_totals = df["volume"].where(in_window, 0.0).groupby(dates).sum()
    min_p = max(3, vol_n // 2)
    day_median_hist = day_totals.rolling(vol_n, min_periods=min_p).median().shift(1)
    vol_median_hist = pd.Series(dates.map(day_median_hist).values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["d_prev"] = d_prev
    out["vol_morning"] = vol_morning
    out["vol_median_hist"] = vol_median_hist
    return out


def generate_signals(df, hora_inicio, hora_entrada, umbral_d, vol_n, hold_bars):
    ind = indicators(df, hora_inicio, hora_entrada, umbral_d, vol_n, hold_bars)

    idx = df.index
    is_entry_hour = pd.Series((idx.hour == hora_entrada) & (idx.minute == 0), index=df.index)

    d_ok = (ind["d_prev"] > umbral_d).fillna(False)
    vol_ok = (ind["vol_morning"] > ind["vol_median_hist"]).fillna(False)

    entries = is_entry_hour & d_ok & vol_ok
    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits