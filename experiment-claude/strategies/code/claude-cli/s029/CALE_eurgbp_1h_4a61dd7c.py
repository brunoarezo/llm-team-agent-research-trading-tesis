import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (12, 22, "int"),
    "drop_k": (0.2, 2.0, "float"),
    "atr_len": (5, 30, "int"),
    "exit_hour": (4, 12, "int"),
    "take_k": (0.2, 2.0, "float"),
}


def indicators(df, entry_hour, drop_k, atr_len, exit_hour, take_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    is_friday = dow == 4
    friday_group_key = date.where(is_friday)
    friday_open = open_.where(is_friday).groupby(friday_group_key).transform("first")
    friday_cum_move = close - friday_open

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow
    out["hour"] = hour
    out["friday_cum_move"] = friday_cum_move
    out["drop_threshold"] = -drop_k * atr
    out["take_threshold"] = take_k * atr
    return out


def generate_signals(df, entry_hour, drop_k, atr_len, exit_hour, take_k):
    ind = indicators(df, entry_hour, drop_k, atr_len, exit_hour, take_k)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = ind["dow"].to_numpy()
    hour = ind["hour"].to_numpy()
    cum_move = ind["friday_cum_move"].to_numpy()
    drop_threshold = ind["drop_threshold"].to_numpy()
    take_threshold = ind["take_threshold"].to_numpy()
    close = df["close"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if dow[i] == 4 and hour[i] == entry_hour:
                cm = cum_move[i]
                th = drop_threshold[i]
                if not math.isnan(cm) and not math.isnan(th) and cm < th:
                    entries_arr[i] = True
                    in_position = True
                    entry_price = close[i]
        else:
            recovered = False
            tk = take_threshold[i]
            if not math.isnan(tk) and not math.isnan(entry_price):
                if (close[i] - entry_price) >= tk:
                    recovered = True

            scheduled_exit = dow[i] == 0 and hour[i] == exit_hour

            if recovered or scheduled_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits