import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_in": (0, 4, "int"),
    "d_out": (0, 4, "int"),
    "n_ret": (3, 15, "int"),
    "k_max": (0.5, 4.0, "float"),
}


def indicators(df, d_in, d_out, n_ret, k_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    price_move_n = close - close.shift(n_ret)
    filter_ratio = price_move_n.abs() / atr20.replace(0, np.nan)

    rolling_low_n = low.rolling(n_ret, min_periods=n_ret).min()

    dates = pd.Series(df.index.date, index=df.index)
    first_bar_of_day = (dates != dates.shift(1)).fillna(True)

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "price_move_n": price_move_n,
            "filter_ratio": filter_ratio,
            "rolling_low_n": rolling_low_n,
            "weekday": weekday,
            "first_bar_of_day": first_bar_of_day.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_in, d_out, n_ret, k_max):
    ind = indicators(df, d_in=d_in, d_out=d_out, n_ret=n_ret, k_max=k_max)

    d_in_i = int(round(d_in))
    d_out_i = int(round(d_out))

    filter_ok = (ind["filter_ratio"] <= k_max).fillna(False)

    entry_day = (ind["weekday"] == d_in_i) & (ind["first_bar_of_day"] == 1)
    entries = (entry_day & filter_ok).fillna(False)

    stop_level = pd.Series(np.where(entries, ind["rolling_low_n"], np.nan), index=df.index)
    stop_level = stop_level.ffill()

    exit_day = (ind["weekday"] == d_out_i) & (ind["first_bar_of_day"] == 1)
    exit_stop = (df["close"] < stop_level) & stop_level.notna()

    exits = (exit_day | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits