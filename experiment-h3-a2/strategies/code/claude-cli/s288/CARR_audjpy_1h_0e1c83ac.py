import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "sma_n": (10, 80, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, sma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    weak_close = close < df["open"]
    trend_filter = close > sma
    is_entry_hour = df.index.hour == hora_entrada

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr14"] = atr14
    out["weak_close"] = weak_close.astype(float)
    out["trend_filter"] = trend_filter.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, sma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    weak_close = close < open_
    trend_filter = close > sma
    is_entry_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    entries = weak_close & trend_filter & is_entry_hour
    entries = entries.fillna(False)
    entries.iloc[: max(sma_n, 14)] = False

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = low.to_numpy()
    atr_arr = atr14.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_low - stop_atr * entry_atr

        exit_idx = None
        time_exit = min(i + hold_bars, n - 1)
        for j in range(i + 1, time_exit + 1):
            if close_arr[j] < stop_level:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = time_exit

        if exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits