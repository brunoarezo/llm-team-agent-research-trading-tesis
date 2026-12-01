import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.5, 3.5, "float"),
    "n_trend": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, k, n_trend, hold_max):
    close = df["close"]

    media = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std()
    banda_inf = media - k * std

    media_trend_ref = media.shift(n_trend)
    tendencia_alcista = media > media_trend_ref

    dist_a_banda = close - banda_inf

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["std"] = std
    out["banda_inf"] = banda_inf
    out["media_trend_ref"] = media_trend_ref
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["dist_a_banda"] = dist_a_banda
    return out


def generate_signals(df, n, k, n_trend, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, n_trend, hold_max)

    cond_extremo = close < ind["banda_inf"]
    cond_tendencia = ind["tendencia_alcista"] > 0.5

    raw_entry = (cond_extremo & cond_tendencia).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media"].to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            media_val = media_arr[i]
            close_val = close_arr[i]
            reverted = (not math.isnan(media_val)) and (close_val > media_val)
            timed_out = bars_in_position >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits