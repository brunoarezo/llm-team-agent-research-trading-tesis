import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}

TOKYO_OPEN_HOUR = 0  # hora (en el índice del dataframe) del arranque de la sesión de Tokio


def indicators(df, ma_n, atr_n, stop_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["close_minus_ma"] = close - ma
    return out


def generate_signals(df, ma_n, atr_n, stop_atr, hold_bars):
    ind = indicators(df, ma_n, atr_n, stop_atr, hold_bars)
    ma = ind["ma"]
    atr = ind["atr"]
    close = df["close"]

    hour = df.index.hour
    dow = df.index.dayofweek

    valid_day = pd.Series(np.isin(dow, [1, 2, 3]), index=df.index)
    tokyo_bar = pd.Series(hour == TOKYO_OPEN_HOUR, index=df.index)
    trend_ok = close > ma

    raw_entry = (
        valid_day
        & tokyo_bar
        & trend_ok
        & ma.notna()
        & atr.notna()
    ).to_numpy()

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = close_arr[i] <= stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = np.nan
            continue

        if raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            stop_level = close_arr[i] - stop_atr * atr_arr[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)