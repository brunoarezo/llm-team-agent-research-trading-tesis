import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_umbral": (0.005, 0.04, "float"),
    "entry_bar": (2, 5, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_periodo": (7, 21, "int"),
}


def _session_bar_number(df):
    day = df.index.normalize()
    day_change = day != day.to_series().shift(1).values
    bar_num = np.zeros(len(df), dtype=int)
    count = 0
    prev_day = None
    for i, d in enumerate(day):
        if d != prev_day:
            count = 1
            prev_day = d
        else:
            count += 1
        bar_num[i] = count
    return pd.Series(bar_num, index=df.index), pd.Series(day, index=df.index)


def _day_open_and_prevclose(df, day):
    day_first_open = df["open"].groupby(day).transform("first")
    unique_days = day.drop_duplicates().sort_values()
    last_close_by_day = df["close"].groupby(day).last()
    prev_close_map = last_close_by_day.shift(1)
    prev_close = day.map(prev_close_map)
    return day_first_open, prev_close


def indicators(df, gap_umbral, entry_bar, stop_atr, atr_periodo):
    bar_num, day = _session_bar_number(df)
    day_open, prev_close = _day_open_and_prevclose(df, day)

    gap = (day_open / prev_close) - 1.0

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["day_open"] = day_open
    out["prev_close"] = prev_close
    out["gap"] = gap
    out["atr"] = atr
    out["close_vs_open"] = df["close"] - day_open
    return out


def generate_signals(df, gap_umbral, entry_bar, stop_atr, atr_periodo):
    ind = indicators(df, gap_umbral, entry_bar, stop_atr, atr_periodo)
    bar_num, day = _session_bar_number(df)

    is_last_bar_of_day = bar_num != bar_num.shift(-1).fillna(-1)
    # recompute last-bar flag without lookahead-violating shift(-1): use next day's change forward
    # Instead determine last bar as the bar right before day changes; compute via day groupby max
    last_bar_num_per_day = bar_num.groupby(day).transform("max")
    is_last_bar_of_day = bar_num == last_bar_num_per_day

    gap_condition = ind["gap"] < -gap_umbral
    entry_bar_condition = bar_num == entry_bar
    weak_condition = df["close"] < ind["day_open"]

    entries = gap_condition & entry_bar_condition & weak_condition
    entries = entries.fillna(False)

    # only one entry per day: since entry_bar condition already pins exactly one bar/day, fine.

    entry_price = df["close"].where(entries).groupby(day).ffill()
    entry_atr = ind["atr"].where(entries).groupby(day).ffill()
    stop_level = entry_price * (1 - stop_atr * entry_atr / entry_price)

    in_position_day = entries.groupby(day).cummax().astype(bool)
    after_entry = in_position_day & (~entries)

    target_hit = after_entry & (df["close"] >= ind["day_open"])
    stop_hit = after_entry & (df["close"] <= stop_level)
    time_exit = after_entry & is_last_bar_of_day

    exits = (target_hit | stop_hit | time_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)