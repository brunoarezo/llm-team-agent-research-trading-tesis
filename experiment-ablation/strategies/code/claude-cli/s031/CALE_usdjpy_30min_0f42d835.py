import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_k": (2, 12, "int"),
    "umbral_atr": (0.2, 2.5, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

_WINDOW_END_HOUR = 0
_WINDOW_END_MINUTE = 0
_ENTRY_HOUR = 0
_ENTRY_MINUTE = 30
_SESSION_CUTOFF_HOUR = 7
_SESSION_CUTOFF_MINUTE = 0


def _true_range(df):
    prev_close = df["close"].shift(1)
    r1 = df["high"] - df["low"]
    r2 = (df["high"] - prev_close).abs()
    r3 = (df["low"] - prev_close).abs()
    return pd.concat([r1, r2, r3], axis=1).max(axis=1)


def indicators(df, ventana_k, umbral_atr, atr_period, hold_bars, stop_atr):
    close = df["close"]
    hour = df.index.hour
    minute = df.index.minute

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    window_end_mask = (hour == _WINDOW_END_HOUR) & (minute == _WINDOW_END_MINUTE)
    entry_bar_mask = (hour == _ENTRY_HOUR) & (minute == _ENTRY_MINUTE)
    cutoff_mask = (hour == _SESSION_CUTOFF_HOUR) & (minute == _SESSION_CUTOFF_MINUTE)

    displacement_raw = close - close.shift(ventana_k)
    displacement_at_window_end = displacement_raw.where(window_end_mask)
    displacement_shifted = displacement_at_window_end.ffill().shift(1)

    close_inicio_ventana_raw = close.shift(ventana_k).where(window_end_mask)
    close_inicio_ventana = close_inicio_ventana_raw.ffill()

    atr_shifted = atr.shift(1)
    atr_at_window_end = atr_shifted.where(window_end_mask)
    atr_ventana = atr_at_window_end.ffill().shift(1)

    threshold = -umbral_atr * atr_ventana

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["displacement"] = displacement_shifted
    out["close_inicio_ventana"] = close_inicio_ventana
    out["threshold"] = threshold
    out["window_end_mask"] = window_end_mask
    out["entry_bar_mask"] = entry_bar_mask
    out["cutoff_mask"] = cutoff_mask
    return out


def generate_signals(df, ventana_k, umbral_atr, atr_period, hold_bars, stop_atr):
    ind = indicators(df, ventana_k, umbral_atr, atr_period, hold_bars, stop_atr)
    close = df["close"]

    entries = (
        ind["entry_bar_mask"]
        & ind["displacement"].notna()
        & (ind["displacement"] < ind["threshold"])
    )
    entries = entries.fillna(False)

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].shift(1).where(entries).ffill()

    time_exit = entries.shift(hold_bars).fillna(False)

    early_exit = close >= ind["close_inicio_ventana"]
    early_exit = early_exit.fillna(False)

    stop_exit = close <= (entry_price - stop_atr * entry_atr)
    stop_exit = stop_exit.fillna(False)

    cutoff_exit = ind["cutoff_mask"].fillna(False)

    exits = time_exit | early_exit | stop_exit | cutoff_exit
    exits = exits & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits