import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (6, 48, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_n": (5, 60, "int"),
}


def indicators(df, hora_entrada, hold_bars, stop_atr, atr_n, ma_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    is_friday = df.index.dayofweek == 4
    # Ultimo cierre y media movil conocidos del viernes, propagados hacia
    # adelante (solo usa datos ya materializados, nunca futuros).
    friday_close = close.where(is_friday).ffill()
    friday_ma = ma.where(is_friday).ffill()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["ma"] = ma
    out["friday_close"] = friday_close
    out["friday_ma"] = friday_ma
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_atr, atr_n, ma_n):
    ind = indicators(df, hora_entrada, hold_bars, stop_atr, atr_n, ma_n)

    is_monday = ind["dayofweek"] == 0
    is_entry_hour = ind["hour"] == hora_entrada
    cobertura_cara = ind["friday_close"] < ind["friday_ma"]

    entries = (is_monday & is_entry_hour & cobertura_cara.fillna(False)).fillna(False)

    pos_id = entries.cumsum()
    has_pos = pos_id > 0

    bars_since_entry = df.groupby(pos_id).cumcount()
    entry_price = df["close"].groupby(pos_id).transform("first")
    atr_at_entry = ind["atr"].groupby(pos_id).transform("first")

    stop_level = entry_price - stop_atr * atr_at_entry
    stop_hit = (df["low"] <= stop_level) & has_pos & atr_at_entry.notna()
    time_exit = (bars_since_entry >= hold_bars) & has_pos

    exits = (stop_hit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits