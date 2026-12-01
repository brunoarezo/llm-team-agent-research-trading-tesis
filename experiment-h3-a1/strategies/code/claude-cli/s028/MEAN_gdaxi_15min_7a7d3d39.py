import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_umbral": (0.4, 1.5, "float"),
    "k_stop": (0.1, 0.6, "float"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, k_umbral, k_stop):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute

    atr = _atr(df, atr_period)

    is_open_bar = (hours == 7) & (minutes == 0)
    is_second_bar = (hours == 7) & (minutes == 15)
    is_exit_bar = (hours == 9) & (minutes == 0)

    # Último close previo a las 07:00 (barra inmediatamente anterior a la apertura)
    prev_close_before_open = pd.Series(np.nan, index=idx)
    prev_close_before_open[is_open_bar] = df["close"].shift(1)[is_open_bar]
    prev_close_before_open = prev_close_before_open.ffill()

    # Close y low de la barra de apertura (07:00), propagados hacia adelante
    # dentro del mismo día para que la barra de entrada (07:15) y la de salida
    # (09:00) puedan usarlos sin mirar al futuro.
    open_bar_close = pd.Series(np.nan, index=idx)
    open_bar_close[is_open_bar] = df["close"][is_open_bar]
    open_bar_close = open_bar_close.ffill()

    open_bar_low = pd.Series(np.nan, index=idx)
    open_bar_low[is_open_bar] = df["low"][is_open_bar]
    open_bar_low = open_bar_low.ffill()

    open_bar_atr = pd.Series(np.nan, index=idx)
    open_bar_atr[is_open_bar] = atr[is_open_bar]
    open_bar_atr = open_bar_atr.ffill()

    # Desplazamiento normalizado de la barra de apertura respecto a la
    # volatilidad reciente (ATR calculado con datos hasta la barra de apertura
    # inclusive, sin usar información futura).
    d = (open_bar_close - prev_close_before_open) / open_bar_atr

    stop_level = open_bar_low - k_stop * open_bar_atr

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["is_open_bar"] = is_open_bar
    out["is_second_bar"] = is_second_bar
    out["is_exit_bar"] = is_exit_bar
    out["d"] = d
    out["stop_level"] = stop_level
    out["prev_close_before_open"] = prev_close_before_open
    out["open_bar_close"] = open_bar_close
    out["open_bar_low"] = open_bar_low

    return out


def generate_signals(df, atr_period, k_umbral, k_stop):
    ind = indicators(df, atr_period, k_umbral, k_stop)

    entries = ind["is_second_bar"] & (ind["d"] < -k_umbral)
    entries = entries.fillna(False)

    exit_time = ind["is_exit_bar"]
    exit_stop = df["close"] < ind["stop_level"]

    exits = (exit_time | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits