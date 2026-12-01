import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_atr": (1.2, 3.5, "float"),
    "tol": (0.05, 0.25, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_atr, mult_atr, tol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr_prev

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["prev_close"] = prev_close
    return out


def generate_signals(df, n_atr, mult_atr, tol, hold_bars):
    ind = indicators(df, n_atr, mult_atr, tol, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    expansion = ind["range_ratio"] > mult_atr
    centered = (ind["close_pos"] >= (0.5 - tol)) & (ind["close_pos"] <= (0.5 + tol))
    down_leg = close < ind["prev_close"]

    signal_bar = expansion & centered & down_leg
    signal_bar = signal_bar.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal.
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    # Nivel de referencia de la barra de señal: el propio close/2 del rango,
    # que es el punto de recuperación objetivo (mitad superior del rango).
    signal_high = high.where(signal_bar)
    signal_low = low.where(signal_bar)
    target_level = signal_high - (signal_high - signal_low) * 0.5
    stop_level = signal_low

    # Propagamos los niveles de la barra de señal hacia adelante mientras
    # dura la posición (sin usar información futura: ffill solo repite el
    # último valor conocido hasta el momento actual).
    target_level = target_level.ffill()
    stop_level = stop_level.ffill()

    # Barras transcurridas desde la última señal (para el límite de hold_bars).
    signal_idx = pd.Series(np.where(signal_bar.values, np.arange(len(df)), np.nan), index=df.index)
    signal_idx = signal_idx.ffill()
    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_signal = bar_pos - signal_idx

    exit_by_recovery = close >= target_level
    exit_by_stop = close < stop_level
    exit_by_time = bars_since_signal >= hold_bars

    exits = (exit_by_recovery | exit_by_stop | exit_by_time) & signal_idx.notna()
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits