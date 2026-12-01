import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 260, "int"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, trend_len, hold_bars):
    close = df["close"]
    sma_trend = close.rolling(trend_len).mean()

    dow = df.index.dayofweek
    dow = pd.Series(dow, index=df.index)

    day_key = df.index.date
    day_key = pd.Series(day_key, index=df.index)
    is_new_day = day_key != day_key.shift(1)
    is_new_day.iloc[0] = True

    bar_in_day = pd.Series(0, index=df.index, dtype=int)
    counter = 0
    prev_key = None
    vals = []
    for k in day_key.values:
        if k != prev_key:
            counter = 0
            prev_key = k
        else:
            counter += 1
        vals.append(counter)
    bar_in_day = pd.Series(vals, index=df.index)

    last_close_prev_day = close.shift(1).where(is_new_day).ffill()

    sma_prev_day = sma_trend.shift(1).where(is_new_day).ffill()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["dow"] = dow
    out["bar_in_day"] = bar_in_day
    out["is_new_day"] = is_new_day
    out["last_close_prev_day"] = last_close_prev_day
    out["sma_prev_day"] = sma_prev_day
    out["trend_ok"] = last_close_prev_day > sma_prev_day
    return out


def generate_signals(df, trend_len, hold_bars):
    ind = indicators(df, trend_len, hold_bars)

    day_key = pd.Series(df.index.date, index=df.index)

    central_day = ind["dow"].isin([1, 2, 3])

    entries = ind["is_new_day"] & central_day & ind["trend_ok"].fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries.values)[0]
    n = len(df)
    day_key_vals = day_key.values

    for pos in entry_idx_positions:
        current_day = day_key_vals[pos]
        exit_pos = pos + hold_bars
        last_pos_of_day = pos
        j = pos
        while j < n and day_key_vals[j] == current_day:
            last_pos_of_day = j
            j += 1

        if exit_pos > last_pos_of_day:
            exit_pos = last_pos_of_day

        exits.iloc[exit_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits