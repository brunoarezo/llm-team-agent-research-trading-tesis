import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_period": (10, 60, "int"),
    "range_percentile": (0.05, 0.5, "float"),
    "ma_period": (10, 80, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, range_period, range_percentile, ma_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    tr_threshold = tr.rolling(
        window=range_period, min_periods=range_period
    ).quantile(range_percentile)

    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "tr_threshold": tr_threshold,
            "ma_close": ma,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_period, range_percentile, ma_period, hold_bars):
    ind = indicators(df, range_period, range_percentile, ma_period, hold_bars)

    tr = ind["true_range"]
    tr_threshold = ind["tr_threshold"]
    ma = ind["ma_close"]
    close = df["close"]

    compression = tr < tr_threshold
    no_desarme = close > ma
    raw_entry = (compression & no_desarme).fillna(False).to_numpy()

    ma_vals = ma.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            ma_i = ma_vals[i]
            desarme = (not np.isnan(ma_i)) and (close.iat[i] < ma_i)
            if bars_held >= hold_bars or desarme:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index).fillna(False).astype(bool)
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries, exits