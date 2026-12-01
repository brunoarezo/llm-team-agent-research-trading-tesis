import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_trend": (50, 150, "int"),
    "lookback_high": (10, 40, "int"),
    "pullback_min": (0.5, 2.0, "float"),
    "pullback_max": (1.5, 4.0, "float"),
    "hold_max": (5, 30, "int"),
}


def _atr(df, lookback=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(lookback, min_periods=lookback).mean()


def indicators(df, ma_trend, lookback_high, pullback_min, pullback_max, hold_max):
    close = df["close"]

    trend_ma = close.rolling(ma_trend, min_periods=ma_trend).mean()
    atr = _atr(df, 14)

    # Máximo de las últimas lookback_high barras, sin incluir información futura.
    rolling_high = close.rolling(lookback_high, min_periods=lookback_high).max()

    # Profundidad del retroceso en unidades de ATR (positivo = caída desde el máximo).
    drawdown = rolling_high - close
    drawdown_atr = drawdown / atr

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["drawdown_atr"] = drawdown_atr
    return out


def generate_signals(df, ma_trend, lookback_high, pullback_min, pullback_max, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_trend, lookback_high, pullback_min, pullback_max, hold_max)
    trend_ma = ind["trend_ma"]
    rolling_high = ind["rolling_high"]
    drawdown_atr = ind["drawdown_atr"]

    uptrend = close > trend_ma
    pullback_ok = (drawdown_atr >= pullback_min) & (drawdown_atr <= pullback_max)
    recovery_bar = close > open_

    entries = (uptrend & pullback_ok & recovery_bar).fillna(False)

    # Salida por recuperación del máximo previo o por ruptura de tendencia.
    exit_breakout = close > rolling_high.shift(1)
    exit_trend_break = close < trend_ma

    exits = (exit_breakout | exit_trend_break).fillna(False)

    # Salida por tiempo máximo en la operación (hold_max barras desde la entrada).
    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = None
    bars_arr = np.full(len(df), np.nan)
    entries_arr = entries.to_numpy()
    for i in range(len(df)):
        if entries_arr[i]:
            last_entry_idx = i
        if last_entry_idx is not None:
            bars_arr[i] = i - last_entry_idx
    bars_since_entry = pd.Series(bars_arr, index=df.index)
    time_exit = bars_since_entry >= hold_max

    exits = (exits | time_exit.fillna(False)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits