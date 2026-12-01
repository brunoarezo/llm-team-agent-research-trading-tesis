import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 250, "int"),
    "european_close_hour": (12, 20, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 6.0, "float"),
}


def indicators(df, sma_n, european_close_hour, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour
    is_last_european_bar = pd.Series(hour == european_close_hour, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "is_last_european_bar": is_last_european_bar.astype(float),
            "close_above_sma": (close > sma).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, european_close_hour, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, sma_n, european_close_hour, atr_n, stop_atr)

    sma = ind["sma"]
    atr = ind["atr"]
    is_last_european_bar = ind["is_last_european_bar"] > 0.5

    trend_ok = close > sma
    valid = sma.notna() & atr.notna()

    entries = is_last_european_bar & trend_ok & valid

    day = pd.Series(df.index.date, index=df.index)
    day_changed = day.ne(day.shift(1))

    n = len(df)
    entries_arr = entries.to_numpy()
    day_changed_arr = day_changed.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    waiting_for_new_session = False

    for i in range(n):
        if in_position:
            # Emergency stop: open loss exceeds stop_atr * ATR at entry
            if not np.isnan(entry_atr):
                open_loss = entry_price - close_arr[i]
                if open_loss > stop_atr * entry_atr:
                    exits_arr[i] = True
                    in_position = False
                    waiting_for_new_session = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    continue

            if waiting_for_new_session and day_changed_arr[i]:
                exits_arr[i] = True
                in_position = False
                waiting_for_new_session = False
                entry_price = np.nan
                entry_atr = np.nan
                continue

            if not day_changed_arr[i]:
                waiting_for_new_session = True

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            waiting_for_new_session = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & valid

    return entries, exits