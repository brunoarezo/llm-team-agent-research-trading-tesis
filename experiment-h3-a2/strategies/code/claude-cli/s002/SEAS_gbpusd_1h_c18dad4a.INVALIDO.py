import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h0": (5, 10, "int"),          # hora UTC de arranque de la sesión europea (apertura de Londres)
    "h_exit": (12, 18, "int"),     # hora UTC de cierre del bloque de máxima actividad (entorno del fixing de las 16:00)
    "range_min": (0.5, 2.5, "float"),  # múltiplo del rango medio que debe superar la barra de entrada
    "n": (5, 30, "int"),           # ventana para el rango medio y el ATR
    "stop_atr": (0.5, 3.0, "float"),   # múltiplo de ATR para el stop de protección
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, h0, h_exit, range_min, n, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = df.index.hour
    day = df.index.normalize()

    bar_range = high - low
    # rango medio de las n barras PREVIAS (excluye la barra actual, sin lookahead)
    avg_range = bar_range.rolling(n, min_periods=n).mean().shift(1)

    tr = _true_range(df)
    atr = tr.rolling(n, min_periods=n).mean()

    bar_return = close - open_

    is_h0 = pd.Series(hour == h0, index=df.index)
    is_hexit = pd.Series(hour == h_exit, index=df.index)

    # condición de entrada evaluada al cierre de la barra h0 del día
    entry_raw = is_h0 & (bar_return > 0) & (bar_range > range_min * avg_range)

    # precio y ATR de la barra de entrada, propagados hacia adelante SOLO dentro del mismo día
    entry_close = close.where(entry_raw)
    entry_atr = atr.where(entry_raw)
    entry_close_ff = entry_close.groupby(day).ffill()
    entry_atr_ff = entry_atr.groupby(day).ffill()

    stop_level = entry_close_ff - stop_atr * entry_atr_ff

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["is_h0"] = is_h0.astype(float)
    out["is_hexit"] = is_hexit.astype(float)
    out["entry_price_ref"] = entry_close_ff
    out["stop_level"] = stop_level
    return out


def generate_signals(df, h0, h_exit, range_min, n, stop_atr):
    ind = indicators(df, h0, h_exit, range_min, n, stop_atr)
    low = df["low"]

    hour = df.index.hour
    is_h0 = pd.Series(hour == h0, index=df.index)
    is_hexit = pd.Series(hour == h_exit, index=df.index)

    entry_raw = (
        is_h0
        & (ind["bar_return"] > 0)
        & (ind["bar_range"] > range_min * ind["avg_range"])
    )

    stop_level = ind["stop_level"]
    # el stop solo puede activarse en barras posteriores a la de entrada
    stop_hit = (low <= stop_level) & stop_level.notna() & (~entry_raw)

    entries = entry_raw.fillna(False).astype(bool)
    exits = (is_hexit | stop_hit).fillna(False).astype(bool)

    return entries, exits