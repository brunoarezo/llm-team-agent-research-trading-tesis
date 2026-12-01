import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 60, "int"),
    "range_cap": (1.0, 4.0, "float"),
    "hold_bars": (1, 18, "int"),
    "entry_day_code": (1, 2, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, ma_fast, ma_slow, range_cap, hold_bars, entry_day_code):
    ma_fast_s = df["close"].rolling(ma_fast).mean()
    ma_slow_s = df["close"].rolling(ma_slow).mean()
    atr_slow = _atr(df, ma_slow)
    range3 = (df["high"].rolling(3).max() - df["low"].rolling(3).min())
    range_ratio = range3 / atr_slow

    weekday = pd.Series(df.index.weekday, index=df.index)
    # entry_day_code: 1 -> martes y miercoles; 2 -> solo miercoles
    if entry_day_code == 1:
        is_entry_day = weekday.isin([1, 2])
    else:
        is_entry_day = weekday.isin([2])

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast_s
    out["ma_slow"] = ma_slow_s
    out["atr_slow"] = atr_slow
    out["range3"] = range3
    out["range_ratio"] = range_ratio
    out["is_entry_day"] = is_entry_day.astype(float)
    return out


def generate_signals(df, ma_fast, ma_slow, range_cap, hold_bars, entry_day_code):
    ind = indicators(df, ma_fast, ma_slow, range_cap, hold_bars, entry_day_code)

    close = df["close"]
    pullback_ok = (close < ind["ma_fast"]) & (close > ind["ma_slow"])
    no_expansion = ind["range_ratio"] <= range_cap
    is_entry_day = ind["is_entry_day"] > 0.5

    entries_raw = is_entry_day & pullback_ok & no_expansion
    entries_raw = entries_raw.fillna(False)

    structure_break = close < ind["ma_slow"]
    structure_break = structure_break.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            exit_now = False
            if structure_break.iloc[i]:
                exit_now = True
            elif bars_since_entry >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits