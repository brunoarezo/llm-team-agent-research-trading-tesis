import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "trend_window": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _trend_filter(df, trend_window):
    sma = df["close"].rolling(trend_window).mean()
    # Se desplaza una posición: en la barra t solo se usa información
    # conocida al cierre de la barra t-1 (sin mirar el futuro).
    sma_prev = sma.shift(1)
    close_prev = df["close"].shift(1)
    return close_prev, sma_prev


def indicators(df, entry_hour, trend_window, hold_bars, atr_mult):
    close_prev, sma_prev = _trend_filter(df, trend_window)
    atr = _atr(df, 14)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close_prev"] = close_prev
    out["sma_trend_prev"] = sma_prev
    out["trend_ok"] = (close_prev > sma_prev).astype(float)
    out["atr14"] = atr
    out["stop_distance"] = atr_mult * atr
    out["bar_hour"] = hour.astype(float)
    out["is_entry_hour"] = (hour == entry_hour).astype(float)
    return out


def generate_signals(df, entry_hour, trend_window, hold_bars, atr_mult):
    close_prev, sma_prev = _trend_filter(df, trend_window)
    atr = _atr(df, 14)
    hour = df.index.hour

    trend_ok = (close_prev > sma_prev).to_numpy()
    hour_ok = hour == entry_hour
    atr_valid = atr.notna().to_numpy()

    closes = df["close"].to_numpy()
    lows = df["low"].to_numpy()
    atr_vals = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    stop_level = -np.inf

    for i in range(n):
        if not in_position:
            if hour_ok[i] and trend_ok[i] and atr_valid[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                stop_level = lows[i] - atr_mult * atr_vals[i]
        else:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_bars
            stop_exit = closes[i] < stop_level
            if time_exit or stop_exit:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits