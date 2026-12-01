import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_min_atr": (0.15, 1.5, "float"),
    "atr_len": (10, 150, "int"),
    "exit_fill_frac": (0.25, 1.25, "float"),
    "hold_bars": (2, 40, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min_atr, atr_len, exit_fill_frac, hold_bars):
    day = _session_day(df.index)
    bar_range = (df["high"] - df["low"])

    is_first_bar = day.values != np.roll(day.values, 1)
    is_first_bar[0] = True
    is_first_bar = pd.Series(is_first_bar, index=df.index)

    is_second_bar = pd.Series(False, index=df.index)
    first_idx_positions = np.where(is_first_bar.values)[0]
    for pos in first_idx_positions:
        if pos + 1 < len(df):
            is_second_bar.iloc[pos + 1] = True

    prev_day_close = pd.Series(np.nan, index=df.index)
    last_close_prev_day = df["close"].where(
        pd.Series(np.append(day.values[1:] != day.values[:-1], True), index=df.index)
    )
    last_close_prev_day = last_close_prev_day.ffill()
    prev_day_close_shifted = last_close_prev_day.shift(1)
    prev_day_close = prev_day_close_shifted.where(is_first_bar).ffill()
    prev_day_close = prev_day_close.where(is_first_bar | is_second_bar)

    atr = bar_range.rolling(atr_len, min_periods=atr_len).mean()
    atr_at_day_start = atr.shift(1).where(is_first_bar).ffill()

    open_first_bar = df["open"].where(is_first_bar).ffill()
    close_first_bar = df["close"].where(is_first_bar).ffill()
    low_first_bar = df["low"].where(is_first_bar).ffill()

    gap = open_first_bar - prev_day_close.ffill()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["is_second_bar"] = is_second_bar
    out["gap"] = gap
    out["atr_at_day_start"] = atr_at_day_start
    out["open_first_bar"] = open_first_bar
    out["close_first_bar"] = close_first_bar
    out["low_first_bar"] = low_first_bar
    out["gap_threshold"] = -gap_min_atr * atr_at_day_start
    out["fill_target"] = open_first_bar + exit_fill_frac * gap.abs()
    out["day"] = day.values
    return out


def generate_signals(df, gap_min_atr, atr_len, exit_fill_frac, hold_bars):
    ind = indicators(df, gap_min_atr, atr_len, exit_fill_frac, hold_bars)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_vals = ind["day"].values
    is_second = ind["is_second_bar"].values
    gap = ind["gap"].values
    gap_thr = ind["gap_threshold"].values
    open_first = ind["open_first_bar"].values
    close_first = ind["close_first_bar"].values
    low_first = ind["low_first_bar"].values
    fill_target = ind["fill_target"].values
    close = df["close"].values

    in_position = False
    entry_pos = -1
    current_day = None

    for i in range(n):
        day_i = day_vals[i]

        if in_position:
            last_bar_of_day = (i == n - 1) or (day_vals[i + 1] != current_day)
            bars_held = i - entry_pos
            exit_now = False
            if not np.isnan(fill_target[i]) and close[i] >= fill_target[i]:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif last_bar_of_day:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
                current_day = None
            continue

        if not in_position and is_second[i]:
            g = gap[i]
            gt = gap_thr[i]
            of = open_first[i]
            cf = close_first[i]
            lf = low_first[i]
            if (not np.isnan(g)) and (not np.isnan(gt)) and (not np.isnan(of)) \
                    and (not np.isnan(cf)) and (not np.isnan(lf)):
                cond_gap = g < gt
                cond_recover = cf > of
                cond_extension = lf <= of
                if cond_gap and cond_recover and cond_extension:
                    entries.iloc[i] = True
                    in_position = True
                    entry_pos = i
                    current_day = day_i

    return entries, exits