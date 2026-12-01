import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, hora_entrada, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)  # ATR conocido al abrir la barra actual (medido en la barra previa)

    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = (hour == hora_entrada).astype(int)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "hour": hour,
            "is_entry_hour": is_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hora_entrada, hold_bars, stop_atr, atr_period)

    open_ = df["open"].values
    close = df["close"].values
    hour = ind["hour"].values
    atr_prev = ind["atr_prev"].values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    stop_amount = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price_move = close[i] - entry_price
            hit_time = bars_held >= hold_bars
            hit_stop = price_move <= -stop_amount

            if hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = 0.0
                stop_amount = 0.0
                bars_held = 0

        if (not in_position) and hour[i] == hora_entrada:
            atr_ref = atr_prev[i]
            if not np.isnan(atr_ref):
                entries_arr[i] = True
                in_position = True
                entry_price = open_[i]
                stop_amount = stop_atr * atr_ref
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits