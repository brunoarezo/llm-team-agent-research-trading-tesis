import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 40, "int"),
    "atr_n": (7, 28, "int"),
    "k": (0.7, 2.2, "float"),
    "hold_bars": (4, 20, "int"),
    "vol_lookback": (20, 80, "int"),
}


def _session_hour(idx):
    return idx.hour


def _in_window(idx, hora_ini=0, ventana=3):
    h = _session_hour(idx)
    fin = (hora_ini + ventana) % 24
    if hora_ini < fin:
        return (h >= hora_ini) & (h < fin)
    else:
        return (h >= hora_ini) | (h < fin)


def indicators(df, sma_n, atr_n, k, hold_bars, vol_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    zscore = (close - sma) / atr.replace(0, np.nan)

    vol_median = volume.rolling(vol_lookback, min_periods=vol_lookback).median()

    window_mask = pd.Series(
        _in_window(df.index, hora_ini=0, ventana=3), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["zscore"] = zscore
    out["vol_median"] = vol_median
    out["low_volume_bar"] = (volume < vol_median).astype(float)
    out["in_window"] = window_mask.astype(float)
    out["overextended"] = (zscore <= -k).astype(float)

    return out


def generate_signals(df, sma_n, atr_n, k, hold_bars, vol_lookback):
    ind = indicators(df, sma_n, atr_n, k, hold_bars, vol_lookback)

    close = df["close"]
    sma = ind["sma"]

    valid = ind["sma"].notna() & ind["atr"].notna() & ind["vol_median"].notna()

    condition = (
        (ind["in_window"] > 0)
        & (ind["overextended"] > 0)
        & (ind["low_volume_bar"] > 0)
        & valid
    )

    entries = condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()

    for pos in entry_positions:
        start = pos + 1
        if start >= n:
            continue
        limit = min(start + hold_bars, n)
        exit_idx = None
        for j in range(start, limit):
            if not np.isnan(sma_arr[j]) and close_arr[j] >= sma_arr[j]:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = limit - 1
        exits.iloc[exit_idx] = True

    entries = entries & ~entries.index.duplicated()
    exits = exits & ~exits.index.duplicated()

    return entries, exits