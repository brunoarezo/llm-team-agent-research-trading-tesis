import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "sma_n": (10, 60, "int"),
    "atr_m": (5, 40, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_bars": (6, 18, "int"),
}


def indicators(df, hora_cierre, sma_n, atr_m, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_m, min_periods=atr_m).mean()

    is_close_hour = (df.index.hour == hora_cierre).astype(int)
    is_close_hour = pd.Series(is_close_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr / atr
    out["is_close_hour"] = is_close_hour
    out["close_above_sma"] = (close > sma).astype(int)
    return out


def generate_signals(df, hora_cierre, sma_n, atr_m, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_m, min_periods=atr_m).mean()

    is_close_hour = df.index.hour == hora_cierre

    trend_ok = close > sma
    vol_ok = tr <= (k * atr)

    entries = pd.Series(is_close_hour & trend_ok.values & vol_ok.values, index=df.index)
    entries = entries.fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    if len(exit_positions) > 0:
        exits_arr = np.zeros(n, dtype=bool)
        exits_arr[exit_positions] = True
        exits = pd.Series(exits_arr, index=df.index)

    # Si una entrada cae demasiado cerca del final de la serie y no hay barra
    # de salida disponible, invalidamos esa entrada para no dejar posiciones
    # abiertas sin señal de cierre.
    if not valid.all():
        invalid_entry_positions = entry_positions[~valid]
        entries_arr = entries.to_numpy().copy()
        entries_arr[invalid_entry_positions] = False
        entries = pd.Series(entries_arr, index=df.index)

    return entries, exits