import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_max": (10, 60, "int"),
    "umbral_dd": (0.01, 0.15, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "ventana_atr": (5, 30, "int"),
    "max_barras": (10, 200, "int"),
}


def indicators(df, ventana_max, umbral_dd, stop_atr, ventana_atr, max_barras):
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
    atr = tr.rolling(ventana_atr, min_periods=ventana_atr).mean()

    rolling_max_close = close.rolling(ventana_max, min_periods=ventana_max).max()
    is_breakout = (close >= rolling_max_close).astype(float)

    def _max_dd(arr):
        running_max = np.maximum.accumulate(arr)
        dd = (running_max - arr) / running_max
        return np.max(dd)

    max_dd = close.rolling(ventana_max, min_periods=ventana_max).apply(_max_dd, raw=True)

    out = pd.DataFrame(
        {
            "atr": atr,
            "rolling_max_close": rolling_max_close,
            "max_dd": max_dd,
            "is_breakout": is_breakout,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_max, umbral_dd, stop_atr, ventana_atr, max_barras):
    ind = indicators(df, ventana_max, umbral_dd, stop_atr, ventana_atr, max_barras)
    close = df["close"]
    atr = ind["atr"]

    condition = (ind["is_breakout"] >= 1.0) & (ind["max_dd"] < umbral_dd)
    condition = condition.fillna(False)
    entries_raw = condition & (~condition.shift(1).fillna(False))

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_close = None
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                highest_close = close.iloc[i]
                bars_in_position = 0
        else:
            bars_in_position += 1
            if close.iloc[i] > highest_close:
                highest_close = close.iloc[i]

            atr_now = atr.iloc[i]
            hit_stop = False
            if pd.notna(atr_now):
                trailing_stop = highest_close - stop_atr * atr_now
                hit_stop = close.iloc[i] < trailing_stop

            hit_time = bars_in_position >= max_barras

            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                highest_close = None
                bars_in_position = 0

    return entries, exits