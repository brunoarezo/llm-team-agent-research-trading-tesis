import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_bars": (20, 150, "int"),
    "lookback_bars": (10, 60, "int"),
    "pullback_pct": (0.005, 0.06, "float"),
    "atr_bars": (10, 40, "int"),
    "max_vol_pct": (0.004, 0.025, "float"),
}


def indicators(df, breakout_bars, lookback_bars, pullback_pct, atr_bars, max_vol_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de las últimas breakout_bars barras, EXCLUYENDO la actual
    rolling_high = high.rolling(breakout_bars).max().shift(1)

    # Retroceso: mínimo relativo (close respecto al rolling_high) dentro de
    # las últimas lookback_bars barras ya cerradas (excluyendo la actual)
    rel_drawdown = (rolling_high - close) / rolling_high
    rel_drawdown_prev = rel_drawdown.shift(1)
    max_pullback_in_window = rel_drawdown_prev.rolling(lookback_bars).max()

    # ATR de atr_bars barras (Wilder simplificado con media simple, sin
    # usar información futura)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_bars).mean()
    atr_pct = atr / close

    # Media móvil de salida (medio período de breakout)
    exit_period = max(2, breakout_bars // 2)
    exit_ma = close.rolling(exit_period).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["rel_drawdown"] = rel_drawdown
    out["max_pullback_in_window"] = max_pullback_in_window
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, breakout_bars, lookback_bars, pullback_pct, atr_bars, max_vol_pct):
    close = df["close"]
    ind = indicators(df, breakout_bars, lookback_bars, pullback_pct, atr_bars, max_vol_pct)

    breakout_cond = close > ind["rolling_high"]
    pullback_cond = ind["max_pullback_in_window"] >= pullback_pct
    vol_cond = ind["atr_pct"] <= max_vol_pct

    entries = (breakout_cond & pullback_cond & vol_cond).fillna(False)

    stop_atr = 2.0
    exit_ma_cond = close < ind["exit_ma"]

    # Máximo alcanzado durante la operación: se calcula como el máximo
    # acumulado desde la última entrada, usando únicamente información
    # pasada/actual (sin shift negativo).
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()

    running_max = close.copy()
    n = len(df)
    high_vals = df["high"].to_numpy()
    entry_idx_arr = entry_idx_ffill.to_numpy()
    rmax = np.full(n, np.nan)
    cur_start = -1
    cur_max = -np.inf
    for i in range(n):
        start = entry_idx_arr[i]
        if np.isnan(start):
            rmax[i] = np.nan
            continue
        if start != cur_start:
            cur_start = start
            cur_max = -np.inf
        if high_vals[i] > cur_max:
            cur_max = high_vals[i]
        rmax[i] = cur_max

    atr_stop_level = rmax - stop_atr * ind["atr"].to_numpy()
    atr_stop_cond = close.to_numpy() < atr_stop_level

    exits = (exit_ma_cond.to_numpy() | np.nan_to_num(atr_stop_cond, nan=False))
    exits = pd.Series(exits, index=df.index).fillna(False)

    return entries, exits