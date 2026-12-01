import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, dia_semana, ma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_new_day = dow != dow.shift(1)
    day_id = is_new_day.cumsum()

    day_open = df.groupby(day_id)["open"].transform("first")
    day_last_close = close.groupby(day_id).transform(
        lambda s: s.shift(1).ffill()
    )
    prev_day_last_close = day_last_close.groupby(day_id).transform("last")

    day_return = close / day_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_new_day
    out["day_id"] = day_id
    out["day_return"] = day_return
    return out


def generate_signals(df, dia_semana, ma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, dia_semana, ma_n, hold_bars, stop_atr)
    ma = ind["ma"]
    atr = ind["atr"]
    dow = ind["dow"]
    is_first_bar_of_day = ind["is_first_bar_of_day"]
    day_id = ind["day_id"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow_vals = dow.values
    is_first_vals = is_first_bar_of_day.values
    day_id_vals = day_id.values
    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    low_vals = low.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    bars_held = 0
    prev_day_id_at_entry_check = -1

    for i in range(n):
        if not in_position:
            if is_first_vals[i] and dow_vals[i] == dia_semana and i > 0:
                cur_day = day_id_vals[i]
                prev_mask_idx = i - 1
                if day_id_vals[prev_mask_idx] != cur_day:
                    prev_close_val = close_vals[prev_mask_idx]
                    prev_day_val = day_id_vals[prev_mask_idx]
                    prev_day_start = i - 1
                    while prev_day_start - 1 >= 0 and day_id_vals[prev_day_start - 1] == prev_day_val:
                        prev_day_start -= 1
                    prev_day_open_val = df["open"].values[prev_day_start]

                    ma_val = ma_vals[prev_mask_idx]

                    if (
                        not np.isnan(ma_val)
                        and not np.isnan(prev_close_val)
                        and prev_close_val > ma_val
                        and prev_close_val > prev_day_open_val
                    ):
                        entries.iloc[i] = True
                        in_position = True
                        entry_idx = i
                        entry_price = close_vals[i]
                        bars_held = 0
        else:
            bars_held += 1
            stop_level = entry_price - stop_atr * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else -np.inf
            hit_stop = low_vals[i] <= stop_level
            hit_time = bars_held >= hold_bars

            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                bars_held = 0

    if in_position:
        exits.iloc[-1] = True

    return entries, exits