import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 30, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, range_n, range_mult, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    # Media de rango y de volumen de las range_n barras previas a cada barra
    # (excluyendo la propia barra), calculada solo con datos ya cerrados.
    avg_range_prev = bar_range.shift(1).rolling(range_n, min_periods=range_n).mean()
    avg_vol_prev = volume.shift(1).rolling(range_n, min_periods=range_n).mean()

    range_ratio = bar_range / avg_range_prev
    vol_ratio = volume / avg_vol_prev

    down_bar = (close < open_).astype(float)

    is_expansion_bar = (
        (range_ratio > range_mult) & (vol_ratio > vol_mult) & (down_bar == 1.0)
    )

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range_prev"] = avg_range_prev
    out["range_ratio"] = range_ratio
    out["avg_vol_prev"] = avg_vol_prev
    out["vol_ratio"] = vol_ratio
    out["down_bar"] = down_bar
    out["is_expansion_bar"] = is_expansion_bar.astype(float)
    out["expansion_high"] = high.where(is_expansion_bar)
    return out


def generate_signals(df, range_n, range_mult, vol_mult, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    avg_range_prev = bar_range.shift(1).rolling(range_n, min_periods=range_n).mean()
    avg_vol_prev = volume.shift(1).rolling(range_n, min_periods=range_n).mean()

    range_ratio = bar_range / avg_range_prev
    vol_ratio = volume / avg_vol_prev
    down_bar = close < open_

    is_expansion_bar = (range_ratio > range_mult) & (vol_ratio > vol_mult) & down_bar

    # La barra de expansión es la inmediatamente anterior a la barra actual.
    prev_is_expansion = is_expansion_bar.shift(1).fillna(False)
    prev_expansion_high = high.shift(1)

    current_up_bar = close > open_

    entries = (prev_is_expansion & current_up_bar).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    expansion_high_arr = prev_expansion_high.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        target_high = expansion_high_arr[i]
        exit_i = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if not np.isnan(target_high) and close_arr[j] > target_high:
                exit_i = j
                break
        if exit_i is None:
            exit_i = limit
        if exit_i > i:
            exits.iloc[exit_i] = True

    return entries, exits