import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "dip_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "fast_n": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, dip_atr, atr_n, fast_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    fast_ma = close.rolling(fast_n, min_periods=fast_n).mean()
    rolling_max = close.rolling(trend_n, min_periods=trend_n).max()
    dip_threshold = rolling_max - dip_atr * atr

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "fast_ma": fast_ma,
            "atr": atr,
            "rolling_max": rolling_max,
            "dip_threshold": dip_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, dip_atr, atr_n, fast_n, hold_max):
    ind = indicators(df, trend_n, dip_atr, atr_n, fast_n, hold_max)
    close = df["close"]

    uptrend = close > ind["trend_ma"]
    dip_condition = close <= ind["dip_threshold"]
    raw_entry = (uptrend & dip_condition).fillna(False)

    exit_fast = (close > ind["fast_ma"]).fillna(False)

    # Copiamos a arrays numpy nuevos (siempre escribibles) en vez de mutar
    # vistas derivadas de columnas de pandas, que pueden venir marcadas
    # como read-only.
    raw_entry_arr = raw_entry.to_numpy(copy=True)
    exit_fast_arr = exit_fast.to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_fast_arr[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s