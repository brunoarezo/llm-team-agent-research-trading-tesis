import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "sma_n": (20, 100, "int"),
    "k_atr": (0.8, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, sma_n, k_atr, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    bar_return = close.pct_change()

    sma = close.rolling(sma_n).mean()

    vol_avg = volume.rolling(atr_n).mean()

    rolling_high_prev = high.shift(1).rolling(atr_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["return_atr_ratio"] = bar_return / atr.replace(0, np.nan) * close
    out["sma"] = sma
    out["volume"] = volume
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg.replace(0, np.nan)
    out["rolling_high_prev"] = rolling_high_prev
    return out


def generate_signals(df, atr_n, sma_n, k_atr, vol_mult, hold_max):
    close = df["close"]
    ind = indicators(df, atr_n, sma_n, k_atr, vol_mult, hold_max)

    atr = ind["atr"]
    bar_return = ind["bar_return"]
    sma = ind["sma"]
    vol_ratio = ind["vol_ratio"]

    threshold_return = -k_atr * (atr / close.shift(1))

    expansion_bajista = bar_return < threshold_return
    estructura_intacta = close > sma
    confirmacion_volumen = vol_ratio > vol_mult

    entries = (
        expansion_bajista
        & estructura_intacta
        & confirmacion_volumen
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    rolling_high_prev = ind["rolling_high_prev"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        target_high = rolling_high_prev[i]
        exit_pos = None
        max_j = min(i + hold_max, n - 1)
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j
        exits.iloc[exit_pos] = True

    return entries, exits