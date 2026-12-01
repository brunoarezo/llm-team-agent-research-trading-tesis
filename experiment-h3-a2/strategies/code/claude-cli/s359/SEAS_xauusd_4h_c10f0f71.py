import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 80, "int"),
    "hold_bars": (2, 18, "int"),
    "stop_pct": (0.01, 0.08, "float"),
    "entry_set": (0, 2, "int"),
}

def _entry_days_from_set(entry_set):
    # 0 -> martes-jueves (tramo central clasico)
    # 1 -> martes-miercoles (sesgo a inicio de tramo)
    # 2 -> miercoles-jueves (sesgo a fin de tramo)
    if entry_set == 0:
        return (1, 2, 3)
    elif entry_set == 1:
        return (1, 2)
    else:
        return (2, 3)

def indicators(df, trend_len, hold_bars, stop_pct, entry_set):
    close = df["close"]
    sma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    day_val = pd.Series(np.where(df.index.weekday <= 4, df.index.weekday, np.nan), index=df.index)

    # primera barra 4h de cada dia (basado en fecha calendario del index)
    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = date_only.ne(date_only.shift(1))
    is_first_bar_of_day.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_trend"] = sma
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["above_trend"] = (close > sma).astype(float)

    return out

def generate_signals(df, trend_len, hold_bars, stop_pct, entry_set):
    close = df["close"]
    n = len(df)

    sma = close.rolling(window=trend_len, min_periods=trend_len).mean()
    above_trend = close > sma

    entry_days = _entry_days_from_set(entry_set)
    weekday = df.index.weekday
    is_entry_weekday = pd.Series(np.isin(weekday, entry_days), index=df.index)

    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = date_only.ne(date_only.shift(1))
    if n > 0:
        is_first_bar_of_day.iloc[0] = True

    entries_raw = is_entry_weekday & is_first_bar_of_day & above_trend
    entries_raw = entries_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] < entry_price * (1.0 - stop_pct)
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if entries_raw_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits