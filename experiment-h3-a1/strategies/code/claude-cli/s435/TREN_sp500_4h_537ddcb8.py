import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (50, 300, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hi_lookback": (5, 40, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, trend_ma, pullback_atr, hi_lookback, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Máximo de cierres de las últimas hi_lookback barras, sin incluir la actual
    # (usamos shift(1) para evitar que el máximo incorpore el propio cierre actual).
    rolling_high_close = close.shift(1).rolling(hi_lookback).max()

    pullback_depth = rolling_high_close - close
    pullback_threshold = pullback_atr * atr

    mid_range = (high + low) / 2.0
    stabilization = (close > open_) & (close > mid_range)

    uptrend = close > sma_trend
    pullback_ok = pullback_depth >= pullback_threshold

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_high_close"] = rolling_high_close
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["mid_range"] = mid_range
    out["uptrend"] = uptrend.astype(float)
    out["pullback_ok"] = pullback_ok.astype(float)
    out["stabilization"] = stabilization.astype(float)
    return out


def generate_signals(df, trend_ma, pullback_atr, hi_lookback, hold_bars):
    ind = indicators(df, trend_ma, pullback_atr, hi_lookback, hold_bars)
    close = df["close"]

    uptrend = ind["uptrend"] > 0.5
    pullback_ok = ind["pullback_ok"] > 0.5
    stabilization = ind["stabilization"] > 0.5

    entry_signal = uptrend & pullback_ok & stabilization
    entry_signal = entry_signal.fillna(False)

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["rolling_high_close"].notna()
    entry_signal = entry_signal & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_hi_level = np.nan
    sma_trend_vals = ind["sma_trend"].values
    close_vals = close.values
    entry_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            # (a) reposición completada: el cierre supera el máximo vigente en la entrada
            if not np.isnan(entry_hi_level) and close_vals[i] > entry_hi_level:
                exit_now = True

            # (b) tiempo máximo en la operación
            if bars_in_trade >= hold_bars:
                exit_now = True

            # (c) pérdida de la tendencia
            if not np.isnan(sma_trend_vals[i]) and close_vals[i] < sma_trend_vals[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_hi_level = np.nan
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_hi_level = ind["rolling_high_close"].values[i]

    return entries, exits