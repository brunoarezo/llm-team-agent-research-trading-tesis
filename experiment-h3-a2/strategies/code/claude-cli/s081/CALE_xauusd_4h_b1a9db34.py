import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.010, "float"),
    "hold_bars": (2, 14, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 28, "int"),
}


def _weekly_friday_return(df):
    dow = df.index.dayofweek  # 0=Mon ... 4=Fri
    week_id = df.index.to_series().dt.isocalendar().year.astype(str) + "-" + \
        df.index.to_series().dt.isocalendar().week.astype(str)

    is_friday = pd.Series(dow == 4, index=df.index)

    friday_open = df["open"].where(is_friday).groupby(week_id).transform("first")
    friday_close = df["close"].where(is_friday).groupby(week_id).transform("last")
    friday_low = df["low"].where(is_friday).groupby(week_id).transform("min")

    friday_ret_week = (friday_close / friday_open) - 1.0

    friday_ret_week = friday_ret_week.groupby(week_id).transform("last")
    friday_low_week = friday_low.groupby(week_id).transform("last")

    friday_ret_week = friday_ret_week.shift(1)
    friday_low_week = friday_low_week.shift(1)

    week_id_shifted = pd.Series(week_id).shift(1)
    same_week_as_prev = pd.Series(week_id).values == week_id_shifted.values
    friday_ret_week = friday_ret_week.where(~same_week_as_prev, np.nan)
    friday_low_week = friday_low_week.where(~same_week_as_prev, np.nan)

    friday_ret_week = friday_ret_week.ffill()
    friday_low_week = friday_low_week.ffill()

    return friday_ret_week, friday_low_week, week_id


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, umbral_ret, hold_bars, stop_atr, atr_period):
    friday_ret_week, friday_low_week, week_id = _weekly_friday_return(df)
    atr = _atr(df, atr_period)

    dow = df.index.dayofweek
    is_monday = pd.Series(dow == 0, index=df.index)

    monday_bar_number = is_monday.astype(int).groupby(week_id).cumsum()
    is_first_monday_bar = is_monday & (monday_bar_number == 1)

    stop_level = friday_low_week - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["friday_return"] = friday_ret_week
    out["friday_low"] = friday_low_week
    out["atr"] = atr
    out["stop_level"] = stop_level
    out["is_first_monday_bar"] = is_first_monday_bar.astype(float)
    return out


def generate_signals(df, umbral_ret, hold_bars, stop_atr, atr_period):
    ind = indicators(df, umbral_ret, hold_bars, stop_atr, atr_period)

    weak_friday = ind["friday_return"] < -umbral_ret
    entries = (ind["is_first_monday_bar"] > 0) & weak_friday
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    stop_levels = ind["stop_level"].to_numpy()
    low_vals = df["low"].to_numpy()

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        stop_lv = stop_levels[pos]

        exit_pos = None
        end_scan = min(time_exit_pos, n - 1)
        for j in range(pos + 1, end_scan + 1):
            if not np.isnan(stop_lv) and low_vals[j] < stop_lv:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = min(time_exit_pos, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits