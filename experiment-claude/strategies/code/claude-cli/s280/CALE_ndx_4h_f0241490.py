import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "dia_entrada": (0, 4, "int"),
    "confirm_bars": (1, 6, "int"),
}


def indicators(df, sma_n, hold_bars, dia_entrada, confirm_bars):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # Condicion de tendencia del dia previo ya cerrado: close por encima de su SMA,
    # materializada antes de la entrada (shift(1) evita usar la barra actual).
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)
    trend_up_prev = (close_prev > sma_prev).astype(float)

    # Confirmacion adicional: la condicion de tendencia se sostiene durante
    # confirm_bars barras consecutivas antes de la entrada (ya desplazadas).
    trend_confirmed = trend_up_prev.rolling(window=confirm_bars, min_periods=confirm_bars).min()

    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    is_entry_day = (weekday == dia_entrada).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["trend_up_prev"] = trend_up_prev
    out["trend_confirmed"] = trend_confirmed
    out["weekday"] = weekday
    out["is_entry_day"] = is_entry_day

    return out


def generate_signals(df, sma_n, hold_bars, dia_entrada, confirm_bars):
    ind = indicators(df, sma_n, hold_bars, dia_entrada, confirm_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_day = ind["is_entry_day"].fillna(0).astype(bool)
    trend_confirmed = ind["trend_confirmed"].fillna(0) >= 1.0

    raw_entries = is_entry_day & trend_confirmed
    entries.loc[raw_entries.index] = raw_entries

    entry_positions = np.flatnonzero(raw_entries.to_numpy())

    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    if len(exit_positions) > 0:
        exit_flags = np.zeros(n, dtype=bool)
        exit_flags[exit_positions] = True
        exits = pd.Series(exit_flags, index=df.index)

    return entries, exits