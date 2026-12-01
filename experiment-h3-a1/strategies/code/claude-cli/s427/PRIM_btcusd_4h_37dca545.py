import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "trend_len": (50, 400, "int"),
    "drawdown_bars": (3, 30, "int"),
    "max_drop": (1.0, 8.0, "float"),
}


def _quantize_hour(h):
    # Las barras son de 4h, así que solo existen horas de cierre
    # múltiplos de 4 (0,4,8,12,16,20). Cualquier valor del parámetro
    # se ajusta a la hora de cierre más cercana en esa rejilla, para
    # que la señal siempre pueda coincidir con una barra real.
    q = int(round(h / 4.0)) % 6
    return q * 4


def _atr(df, length=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=length, min_periods=length).mean()
    return atr


def indicators(df, entry_hour, exit_hour, trend_len, drawdown_bars, max_drop):
    close = df["close"]

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    atr14 = _atr(df, 14)

    rolling_max_close = close.rolling(window=drawdown_bars, min_periods=drawdown_bars).max()
    drop = rolling_max_close - close
    drop_limit = max_drop * atr14

    entry_q = _quantize_hour(entry_hour)
    exit_q = _quantize_hour(exit_hour)
    hours = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["rolling_max_close"] = rolling_max_close
    out["drop_from_max"] = drop
    out["drop_limit"] = drop_limit
    out["hour"] = hours
    out["entry_hour_quant"] = entry_q
    out["exit_hour_quant"] = exit_q
    out["trend_ok"] = (close > sma_trend).astype(float)
    out["drawdown_ok"] = (drop <= drop_limit).astype(float)
    return out


def generate_signals(df, entry_hour, exit_hour, trend_len, drawdown_bars, max_drop):
    close = df["close"]

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    atr14 = _atr(df, 14)

    rolling_max_close = close.rolling(window=drawdown_bars, min_periods=drawdown_bars).max()
    drop = rolling_max_close - close
    drop_limit = max_drop * atr14

    trend_ok = close > sma_trend
    drawdown_ok = drop <= drop_limit

    entry_q = _quantize_hour(entry_hour)
    exit_q = _quantize_hour(exit_hour)
    hours = df.index.hour

    is_entry_hour = pd.Series(hours == entry_q, index=df.index)
    is_exit_hour = pd.Series(hours == exit_q, index=df.index)

    valid = sma_trend.notna() & atr14.notna() & rolling_max_close.notna()

    entries = is_entry_hour & trend_ok & drawdown_ok & valid
    exits = is_exit_hour

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits