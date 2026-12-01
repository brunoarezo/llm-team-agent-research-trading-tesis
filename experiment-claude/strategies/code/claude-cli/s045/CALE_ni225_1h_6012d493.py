import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (0, 3, "int"),
    "hold_bars": (2, 12, "int"),
    "k_stop": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, hora_apertura, hold_bars, k_stop, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    hour = df.index.hour
    dow = df.index.dayofweek  # 0=lunes ... 4=viernes

    is_session_open_bar = (hour == hora_apertura)

    day_key = df.index.normalize()
    prev_day_last_close = pd.Series(np.nan, index=df.index)
    unique_days = day_key.unique()
    last_close_by_day = {}
    for d in unique_days:
        mask = day_key == d
        last_close_by_day[d] = close[mask].iloc[-1]

    sorted_days = sorted(unique_days)
    prev_close_map = {}
    for i, d in enumerate(sorted_days):
        if i == 0:
            prev_close_map[d] = np.nan
        else:
            prev_close_map[d] = last_close_by_day[sorted_days[i - 1]]

    prev_day_last_close = day_key.map(prev_close_map)
    prev_day_last_close = pd.Series(prev_day_last_close, index=df.index)

    bar_bullish = close > open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hour"] = hour
    out["dow"] = dow
    out["is_open_bar"] = is_session_open_bar
    out["prev_day_last_close"] = prev_day_last_close
    out["bar_bullish"] = bar_bullish
    out["close_gt_prev_close"] = close > prev_day_last_close
    return out


def generate_signals(df, hora_apertura, hold_bars, k_stop, atr_period):
    ind = indicators(df, hora_apertura, hold_bars, k_stop, atr_period)
    close = df["close"]

    dias_validos = ind["dow"].isin([1, 2, 3, 4])  # martes a viernes

    setup_bar = (
        ind["is_open_bar"]
        & ind["bar_bullish"]
        & dias_validos
        & ind["close_gt_prev_close"]
    )

    entries = setup_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_price_arr = np.full(n, np.nan)
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_time_exit = bars_held >= hold_bars
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            if hit_time_exit or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_arr[i]
            if np.isnan(atr_val):
                stop_level = np.nan
            else:
                stop_level = entry_price - k_stop * atr_val

    return entries, exits