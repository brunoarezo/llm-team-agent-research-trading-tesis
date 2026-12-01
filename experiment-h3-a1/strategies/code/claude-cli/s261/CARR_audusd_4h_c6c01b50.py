import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "atr_frac": (-1.0, 1.0, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, sma_n, atr_n, atr_frac, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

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

    bar_return = close.pct_change(1)
    threshold = atr_frac * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["threshold"] = threshold
    out["above_sma"] = close > sma
    return out


def generate_signals(df, sma_n, atr_n, atr_frac, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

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

    bar_return_prev = close.pct_change(1).shift(1)
    threshold = atr_frac * (atr.shift(1) / close.shift(1))

    structure_ok = close > sma
    # No se persigue un impulso ya extendido: la barra previa fue negativa
    # o su retorno quedo por debajo del umbral (que puede ser negativo,
    # cero o positivo segun atr_frac).
    not_extended = bar_return_prev < threshold

    entries = (structure_ok & not_extended).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    atr_arr = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        atr_at_entry = atr_arr[i]
        stop_level = (
            entry_price - stop_atr * atr_at_entry
            if not np.isnan(atr_at_entry)
            else -np.inf
        )
        exit_j = None
        time_limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            if not np.isnan(sma_arr[j]) and close_arr[j] < sma_arr[j]:
                exit_j = j
                break
            if close_arr[j] <= stop_level:
                exit_j = j
                break
            if j >= time_limit:
                exit_j = j
                break
        if exit_j is None:
            exit_j = n - 1
        exits.iloc[exit_j] = True

    return entries, exits