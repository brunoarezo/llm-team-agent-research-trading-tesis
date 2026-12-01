import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "atr_n": (5, 30, "int"),
    "sma_n": (10, 60, "int"),
    "hold_bars": (2, 4, "int"),
}


def indicators(df, hora_entrada, atr_n, sma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_median100 = atr.rolling(100).median()

    sma = close.rolling(sma_n).mean()

    low_min_atr = low.rolling(atr_n).min()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_median100"] = atr_median100
    out["sma"] = sma
    out["low_min_atr"] = low_min_atr
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, atr_n, sma_n, hold_bars):
    ind = indicators(df, hora_entrada, atr_n, sma_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour = ind["hour"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    atr_median100 = ind["atr_median100"].to_numpy()
    sma = ind["sma"].to_numpy()
    low_min_atr = ind["low_min_atr"].to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = close[i] < stop_level if not math.isnan(stop_level) else False
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
            continue

        if math.isnan(atr[i]) or math.isnan(atr_median100[i]) or math.isnan(sma[i]) or math.isnan(low_min_atr[i]):
            continue

        cond_hour = hour[i] == hora_entrada
        cond_low_vol = atr[i] < atr_median100[i]
        cond_above_sma = close[i] > sma[i]

        if cond_hour and cond_low_vol and cond_above_sma:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            stop_level = low_min_atr[i]

    return entries, exits