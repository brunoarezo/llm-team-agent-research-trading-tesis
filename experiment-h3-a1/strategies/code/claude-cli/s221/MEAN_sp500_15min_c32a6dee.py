import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 5.0, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "close_pos": (0.05, 0.5, "float"),
    "n": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vol_mult, range_mult, close_pos, n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Mediana de volumen y ATR calculados SOLO con barras previas ya cerradas
    vol_median_prev = volume.shift(1).rolling(n, min_periods=n).median()
    atr_prev = tr.shift(1).rolling(n, min_periods=n).mean()

    vol_ratio = volume / vol_median_prev
    range_ratio = rng / atr_prev
    close_position = (close - low) / rng_safe
    bar_return = (close - open_) / open_

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_median_prev"] = vol_median_prev
    out["vol_ratio"] = vol_ratio
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["bar_mid"] = (high + low) / 2.0
    return out


def generate_signals(df, vol_mult, range_mult, close_pos, n, hold_max):
    ind = indicators(df, vol_mult, range_mult, close_pos, n, hold_max)

    # Condición evaluada sobre la propia barra (ya cerrada) que actúa como "barra de señal"
    raw_cond = (
        (ind["vol_ratio"] > vol_mult)
        & (ind["range_ratio"] > range_mult)
        & (ind["close_position"] < close_pos)
        & (ind["bar_return"] < 0)
    ).fillna(False).to_numpy(dtype=bool)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    mids = ind["bar_mid"].to_numpy(dtype=float)

    n_rows = len(df)
    entries_arr = np.zeros(n_rows, dtype=bool)
    exits_arr = np.zeros(n_rows, dtype=bool)

    in_pos = False
    mid_ref = np.nan
    low_ref = np.nan
    bars_held = 0

    for i in range(n_rows):
        if in_pos:
            bars_held += 1
            exit_now = (
                (closes[i] > mid_ref)
                or (closes[i] < low_ref)
                or (bars_held >= hold_max)
            )
            if exit_now:
                exits_arr[i] = True
                in_pos = False
                mid_ref = np.nan
                low_ref = np.nan
                bars_held = 0

        # Entrada en la apertura de la barra siguiente a la barra de señal (i-1)
        if (not in_pos) and (not exits_arr[i]) and i > 0 and raw_cond[i - 1]:
            entries_arr[i] = True
            in_pos = True
            mid_ref = mids[i - 1]
            low_ref = lows[i - 1]
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)
    return entries, exits