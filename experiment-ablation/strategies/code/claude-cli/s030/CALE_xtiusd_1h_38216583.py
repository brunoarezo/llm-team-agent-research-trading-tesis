import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "k_drop": (0.4, 1.2, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_bars": (8, 24, "int"),
    "stop_mult": (1.0, 2.5, "float"),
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
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, atr_period, k_drop, vol_lookback, hold_bars, stop_mult):
    atr = _atr(df, atr_period)

    day = df.index.normalize()
    day_open = df.groupby(day)["open"].transform("first")

    drop_from_open = day_open - df["close"]
    drop_threshold = k_drop * atr

    range_ = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / range_

    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()

    weekday = df.index.dayofweek  # miércoles=2, jueves=3

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["day_open"] = day_open
    out["drop_from_open"] = drop_from_open
    out["drop_threshold"] = drop_threshold
    out["close_position"] = close_position
    out["volume_median"] = vol_median
    out["weekday"] = weekday
    return out


def generate_signals(df, atr_period, k_drop, vol_lookback, hold_bars, stop_mult):
    ind = indicators(df, atr_period, k_drop, vol_lookback, hold_bars, stop_mult)

    valid_day = ind["weekday"].isin([2, 3])  # miércoles y jueves
    fell_enough = ind["drop_from_open"] >= ind["drop_threshold"]
    closed_upper_half = df["close"] > (df["low"] + 0.5 * (df["high"] - df["low"]))
    volume_spike = df["volume"] > ind["volume_median"]

    raw_signal = (
        valid_day
        & fell_enough
        & closed_upper_half
        & volume_spike
        & ind["atr"].notna()
        & ind["volume_median"].notna()
    ).fillna(False)

    day = df.index.normalize()
    day_group = pd.Series(day, index=df.index)

    # Como máximo una entrada por día: solo la primera barra válida de cada día.
    already_signaled_today = raw_signal.groupby(day_group).cumsum()
    first_signal_of_day = raw_signal & (already_signaled_today == 1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price_arr = df["open"].values * np.nan
    stop_price_arr = df["open"].values * np.nan
    day_open_vals = ind["day_open"].values
    atr_vals = ind["atr"].values
    close_vals = df["close"].values
    low_vals = df["low"].values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    entry_day_open = np.nan

    signal_arr = first_signal_of_day.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = low_vals[i] <= stop_price
            recovered_open = close_vals[i] >= entry_day_open
            time_exit = bars_held >= hold_bars

            if hit_stop or recovered_open or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if signal_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            atr_now = atr_vals[i]
            stop_price = entry_price - stop_mult * atr_now
            entry_day_open = day_open_vals[i]

    return entries, exits