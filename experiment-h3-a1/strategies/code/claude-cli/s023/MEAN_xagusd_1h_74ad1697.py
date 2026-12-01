import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "drop_atr": (0.3, 2.5, "float"),
    "target_atr": (0.3, 2.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, atr_period, drop_atr, target_atr, stop_atr, hold_bars):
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

    hour = df.index.hour
    day = df.index.normalize()

    close_at_13 = close.where(hour == 13)
    # ffill dentro de cada dia: solo propaga hacia adelante en el tiempo,
    # nunca usa una barra futura respecto a la barra actual.
    ref_close_13 = close_at_13.groupby(day).ffill()

    cum_change = close - ref_close_13

    out = pd.DataFrame(
        {
            "atr": atr,
            "ref_close_13": ref_close_13,
            "cum_change": cum_change,
            "drop_threshold": -drop_atr * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, drop_atr, target_atr, stop_atr, hold_bars):
    ind = indicators(df, atr_period, drop_atr, target_atr, stop_atr, hold_bars)

    hour = df.index.hour
    close = df["close"]
    atr = ind["atr"]
    cum_change = ind["cum_change"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1
            price = close.iloc[i]
            target_hit = price >= entry_price + target_atr * entry_atr
            stop_hit = price <= entry_price - stop_atr * entry_atr
            time_hit = bars_held >= hold_bars

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if hour[i] == 16:
                a = atr.iloc[i]
                cc = cum_change.iloc[i]
                if not (math.isnan(a) or math.isnan(cc)) and cc < -drop_atr * a:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close.iloc[i]
                    entry_atr = a
                    bars_held = 0

    return entries, exits