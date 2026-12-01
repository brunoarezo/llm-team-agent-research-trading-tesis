import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def indicators(df, k, n_atr, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_open = open_.groupby(week_id).transform("first")
    cum_return_mon_wed = close / week_open - 1.0

    close_ma_k = close.rolling(k, min_periods=k).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    day_close_hour = 20

    last_bar_of_wed = (weekday == 2) & (hour == day_close_hour)
    last_bar_of_week = (weekday == 4) & (hour == day_close_hour)

    entry_condition = (
        last_bar_of_wed
        & (cum_return_mon_wed < 0)
        & (close < close_ma_k)
    )

    tp_threshold = tp_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "week_open": week_open,
            "cum_return_mon_wed": cum_return_mon_wed,
            "close_ma_k": close_ma_k,
            "last_bar_of_wed": last_bar_of_wed.astype(int),
            "last_bar_of_week": last_bar_of_week.astype(int),
            "entry_condition": entry_condition.astype(int),
            "tp_threshold": tp_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, n_atr, tp_atr):
    ind = indicators(df, k, n_atr, tp_atr)

    entry_cond = ind["entry_condition"].astype(bool).to_numpy()
    exit_cond_week = ind["last_bar_of_week"].astype(bool).to_numpy()
    tp_threshold = ind["tp_threshold"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_tp_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_tp_level = tp_threshold[i]
        else:
            move = close[i] - entry_price
            hit_tp = (
                not np.isnan(entry_tp_level)
                and entry_tp_level > 0
                and move > entry_tp_level
            )
            if hit_tp or exit_cond_week[i]:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_tp_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits