import pandas as pd
import numpy as np

PARAM_SPACE = {
    "friday_bars": (1, 6, "int"),
    "range_mult": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _friday_window(df, friday_bars):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    return (dow == 4) & (hour >= (24 - 4 * friday_bars))


def _bars_since_monday(df):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    prev_dow = dow.shift(1)
    monday_start = (dow == 0) & (prev_dow != 0)
    group_id = monday_start.cumsum()
    bars_since = pd.Series(np.arange(len(df)), index=df.index)
    bars_since = bars_since.groupby(group_id).cumcount() + 1
    valid = group_id > 0
    bars_since = bars_since.where(valid)
    return bars_since, valid


def indicators(df, friday_bars, range_mult, atr_n, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    friday_window = _friday_window(df, friday_bars)
    bearish = (df["close"] < df["open"]) | (df["close"] < df["close"].shift(1))
    range_contained = tr < (range_mult * atr)

    raw_entries = friday_window & range_contained & bearish & atr.notna()
    entry_high_ffill = df["high"].where(raw_entries).ffill()

    bars_since_monday, valid_since_monday = _bars_since_monday(df)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["friday_window"] = friday_window.astype(int)
    out["bearish"] = bearish.astype(int)
    out["range_contained"] = range_contained.astype(int)
    out["entry_high_ffill"] = entry_high_ffill
    out["bars_since_monday"] = bars_since_monday
    out["valid_since_monday"] = valid_since_monday.astype(int)
    return out


def generate_signals(df, friday_bars, range_mult, atr_n, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    friday_window = _friday_window(df, friday_bars)
    bearish = (df["close"] < df["open"]) | (df["close"] < df["close"].shift(1))
    range_contained = tr < (range_mult * atr)

    entries = friday_window & range_contained & bearish & atr.notna()
    entries = entries.fillna(False)

    entry_high_ffill = df["high"].where(entries).ffill()
    breakout_exit = (df["high"] > entry_high_ffill).fillna(False)

    bars_since_monday, valid_since_monday = _bars_since_monday(df)
    hold_exit = (valid_since_monday & (bars_since_monday == hold_bars)).fillna(False)

    exits = (breakout_exit | hold_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)