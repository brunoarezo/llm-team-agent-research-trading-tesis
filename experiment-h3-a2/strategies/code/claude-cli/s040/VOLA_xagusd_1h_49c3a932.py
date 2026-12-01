import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, range_mult, vol_n, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = true_range.rolling(atr_n, min_periods=atr_n).mean()
    # media de referencia previa a la barra actual (evita usar el TR de la propia barra en su umbral)
    atr_avg_prev = atr_avg.shift(1)

    range_expansion = true_range / atr_avg_prev

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    bar_return = close - open_

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_avg_prev = vol_avg.shift(1)
    vol_expansion = volume / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg_prev"] = atr_avg_prev
    out["range_expansion"] = range_expansion
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_expansion"] = vol_expansion
    return out


def generate_signals(df, atr_n, range_mult, vol_n, vol_mult, hold_bars):
    ind = indicators(df, atr_n, range_mult, vol_n, vol_mult, hold_bars)

    panic_bar = (
        (ind["range_expansion"] > range_mult)
        & (ind["close_position"] < (1.0 / 3.0))
        & (ind["bar_return"] < 0)
        & (ind["vol_expansion"] > vol_mult)
    )
    panic_bar = panic_bar.fillna(False)

    # la señal de la barra cerrada activa la entrada en la barra siguiente
    entries = panic_bar.shift(1).fillna(False)

    entry_bar_high = df["high"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = df["close"].to_numpy()

    for i in entry_idx:
        target_high = entry_bar_high.iloc[i]
        exit_i = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i, max_j + 1):
            if j == i:
                continue
            if not np.isnan(target_high) and close_arr[j] > target_high:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i < n:
            exits.iloc[exit_i] = True

    entries = entries & ~entries.index.to_series().isin([])  # no-op para mantener dtype bool
    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits