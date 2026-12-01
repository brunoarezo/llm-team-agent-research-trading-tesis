import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_weekday": (0, 2, "int"),
    "hold_bars": (4, 30, "int"),
    "ma_len": (20, 220, "int"),
    "vol_cap": (1.2, 3.0, "float"),
}


def indicators(df, entry_weekday, hold_bars, ma_len, vol_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr_median = atr.rolling(250, min_periods=250).median()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "atr_median": atr_median,
            "weekday": weekday,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_weekday, hold_bars, ma_len, vol_cap):
    close = df["close"]
    ind = indicators(df, entry_weekday, hold_bars, ma_len, vol_cap)
    ma = ind["ma"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]
    weekday = ind["weekday"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_new_week_day = weekday == entry_weekday
    prev_weekday = weekday.shift(1)
    is_first_bar_of_day = (weekday != prev_weekday) | (weekday.index.to_series().index == df.index[0])

    valid = ma.notna() & atr.notna() & atr_median.notna()

    above_ma = close > ma
    vol_ok = atr <= (vol_cap * atr_median)

    entry_candidate = is_new_week_day & is_first_bar_of_day & above_ma & vol_ok & valid

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma.values
    entry_cand_vals = entry_candidate.values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cand_vals[i]:
                entries_vals[i] = True
                in_position = True
                entry_idx = i
        else:
            below_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])
            time_exit = (i - entry_idx) >= hold_bars
            if below_ma or time_exit:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits