import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_trend": (40, 400, "int"),
    "n_fast": (5, 30, "int"),
    "atr_len": (10, 50, "int"),
    "pb_atr": (0.3, 3.0, "float"),
    "trail_atr": (1.0, 6.0, "float"),
}


def indicators(df, n_trend, n_fast, atr_len, pb_atr, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Tendencia de fondo: SMA larga y su pendiente (desplazada un cuarto de
    # la ventana de tendencia, con piso para no degenerar en ventanas chicas).
    slope_lag = max(5, n_trend // 4)
    sma_trend = close.rolling(n_trend).mean()
    sma_trend_shift = sma_trend.shift(slope_lag)

    sma_fast = close.rolling(n_fast).mean()

    # ATR causal (sin usar la barra futura).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    # Profundidad del retroceso: cuánto cayó el cierre respecto del máximo
    # de cierres de la ventana de tendencia, medido en unidades de ATR.
    roll_max_close = close.rolling(n_trend).max()
    drawdown_atr = (roll_max_close - close) / atr.replace(0, np.nan)

    # Peor retroceso visto en una ventana reciente fija de barras ya
    # cerradas (no incluye la barra actual, solo pasado conocido).
    pb_window = 8
    pullback_recent = drawdown_atr.shift(1).rolling(pb_window).max()

    trend_up = (sma_trend > sma_trend_shift) & (close > sma_trend)
    resumed = (close > high.shift(1)) & (close > sma_fast)

    # Proxy causal del máximo de cierres "desde la entrada": máximo rodante
    # sobre la ventana de tendencia, usado también para el trailing stop.
    rolling_peak = close.rolling(n_trend).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_shift"] = sma_trend_shift
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["drawdown_atr"] = drawdown_atr
    out["pullback_recent"] = pullback_recent
    out["trend_up"] = trend_up.astype(float)
    out["resumed"] = resumed.astype(float)
    out["rolling_peak"] = rolling_peak
    out["trail_level"] = rolling_peak - trail_atr * atr
    return out


def generate_signals(df, n_trend, n_fast, atr_len, pb_atr, trail_atr):
    ind = indicators(df, n_trend, n_fast, atr_len, pb_atr, trail_atr)
    close = df["close"]

    pullback_ok = ind["pullback_recent"] >= pb_atr
    trend_up = ind["trend_up"] > 0.5
    resumed = ind["resumed"] > 0.5

    entries = trend_up & pullback_ok & resumed
    entries = entries.fillna(False)

    exit_trend_lost = close < ind["sma_trend"]
    exit_trailing = close < ind["trail_level"]
    exits = (exit_trend_lost | exit_trailing).fillna(False)

    entries = entries & ~entries.shift(1).fillna(False)

    return entries, exits