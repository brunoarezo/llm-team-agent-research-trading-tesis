import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_period": (100, 300, "int"),
    "trend_slope_lookback": (10, 40, "int"),
    "rsi_period": (7, 25, "int"),
    "rsi_pullback_level": (30.0, 45.0, "float"),
    "atr_stop_mult": (1.5, 4.0, "float"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _atr(df, period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def indicators(df, trend_period, trend_slope_lookback, rsi_period, rsi_pullback_level, atr_stop_mult):
    close = df["close"]

    sma_trend = close.rolling(trend_period, min_periods=trend_period).mean()
    sma_trend_prev = sma_trend.shift(trend_slope_lookback)
    trend_slope_up = sma_trend > sma_trend_prev
    above_trend = close > sma_trend

    rsi = _rsi(close, rsi_period)
    atr = _atr(df, 14)

    # Retroceso somero: RSI cae por debajo del nivel en alguna de las 3 barras previas
    # (incluyendo la actual) sin que el close haya perforado la sma de tendencia.
    rsi_below_recent = (
        (rsi < rsi_pullback_level).rolling(3, min_periods=1).max().astype(bool)
    )
    close_above_recent = (
        (close > sma_trend).rolling(3, min_periods=1).min().astype(bool)
    )
    shallow_pullback = rsi_below_recent & close_above_recent

    rsi_cross_up = (rsi >= rsi_pullback_level) & (rsi.shift(1) < rsi_pullback_level)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["trend_slope_up"] = trend_slope_up
    out["above_trend"] = above_trend
    out["rsi"] = rsi
    out["atr"] = atr
    out["shallow_pullback"] = shallow_pullback
    out["rsi_cross_up"] = rsi_cross_up
    return out


def generate_signals(df, trend_period, trend_slope_lookback, rsi_period, rsi_pullback_level, atr_stop_mult):
    ind = indicators(df, trend_period, trend_slope_lookback, rsi_period, rsi_pullback_level, atr_stop_mult)
    close = df["close"]

    trend_ok = ind["above_trend"] & ind["trend_slope_up"]

    # El retroceso somero debe haberse dado en alguna de las últimas 3 barras
    # anteriores al cruce (usamos el estado ya calculado antes del cruce actual).
    pullback_prior = ind["shallow_pullback"].shift(1).fillna(False).astype(bool)

    entries = trend_ok & ind["rsi_cross_up"] & pullback_prior
    entries = entries.fillna(False)

    take_profit = ind["rsi"] > 70.0
    trend_broken = close < ind["sma_trend"]

    entry_price = close.where(entries).ffill()
    vol_stop = close < (entry_price - atr_stop_mult * ind["atr"])

    exits = (take_profit | trend_broken | vol_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits