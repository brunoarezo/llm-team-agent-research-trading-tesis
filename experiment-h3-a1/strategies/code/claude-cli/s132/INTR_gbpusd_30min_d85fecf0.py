import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 15, "int"),
    "hold_bars": (1, 6, "int"),
    "take_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, hora_entrada, hold_bars, take_atr, atr_period):
    idx = df.index
    day = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx).normalize()

    day_series = pd.Series(day, index=idx)
    first_close_of_day = df.groupby(day_series)["close"].transform("first")
    ret_intraday = df["close"] / first_close_of_day - 1.0

    atr14 = _atr(df, atr_period)

    hour = idx.hour if hasattr(idx, "hour") else pd.to_datetime(idx).hour
    minute = idx.minute if hasattr(idx, "minute") else pd.to_datetime(idx).minute
    hour = pd.Series(hour, index=idx)
    minute = pd.Series(minute, index=idx)

    is_entry_hour = (hour == hora_entrada) & (minute == 0)

    dow = idx.dayofweek if hasattr(idx, "dayofweek") else pd.to_datetime(idx).dayofweek
    dow = pd.Series(dow, index=idx)
    is_weekday = dow < 5

    out = pd.DataFrame(index=idx)
    out["ret_intraday"] = ret_intraday
    out["atr14"] = atr14
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_weekday"] = is_weekday.astype(float)
    return out


def generate_signals(df, hora_entrada, hold_bars, take_atr, atr_period):
    ind = indicators(df, hora_entrada, hold_bars, take_atr, atr_period)

    entry_condition = (
        (ind["is_entry_hour"] > 0)
        & (ind["is_weekday"] > 0)
        & (ind["ret_intraday"] < 0.0)
    )
    entries = entry_condition.fillna(False)
    entries = entries.reindex(df.index, fill_value=False).astype(bool)

    n = len(df)
    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_take = False
            if not np.isnan(atr[entry_idx]) and not np.isnan(entry_price) and entry_price != 0:
                ret_from_entry = close[i] / entry_price - 1.0
                threshold = take_atr * atr[entry_idx] / entry_price
                if ret_from_entry >= threshold:
                    hit_take = True

            if bars_held >= hold_bars or hit_take:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits