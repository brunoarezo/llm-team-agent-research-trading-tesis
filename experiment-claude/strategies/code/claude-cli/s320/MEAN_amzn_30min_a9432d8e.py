import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "sd_n": (5, 30, "int"),
    "k_sd": (1.0, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ma_n, sd_n, k_sd, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = ret.rolling(window=sd_n, min_periods=sd_n).std()

    lower_band = ma - k_sd * sd * ma

    is_first_bar_of_day = df.index.to_series().dt.date != df.index.to_series().dt.date.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd_ret"] = sd
    out["lower_band"] = lower_band
    out["ret"] = ret
    out["is_first_bar_of_day"] = is_first_bar_of_day
    return out


def generate_signals(df, ma_n, sd_n, k_sd, hold_bars):
    close = df["close"]
    ind = indicators(df, ma_n, sd_n, k_sd, hold_bars)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    ret = ind["ret"]
    is_first_bar_of_day = ind["is_first_bar_of_day"]

    day = df.index.to_series().dt.date

    raw_entry_cond = (close < lower_band) & (ret < 0) & (~is_first_bar_of_day) & ma.notna() & ret.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    current_day = None

    idx_list = df.index
    n = len(idx_list)

    day_already_entered = set()

    for i in range(n):
        today = day.iloc[i]

        if in_position:
            is_last_bar_of_day = (i == n - 1) or (day.iloc[i + 1] != today)
            bars_held = i - entry_idx

            exit_signal = (close.iloc[i] > ma.iloc[i]) or is_last_bar_of_day or (bars_held >= hold_bars)

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
            continue

        if raw_entry_cond.iloc[i] and today not in day_already_entered:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            day_already_entered.add(today)

    return entries, exits