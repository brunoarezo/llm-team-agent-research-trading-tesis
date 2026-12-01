import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 100, "int"),      # periodo de la SMA de tendencia (4h bars)
    "rsi_n": (5, 30, "int"),          # periodo del RSI
    "rsi_umbral": (20.0, 50.0, "float"),  # techo de RSI para considerar "retroceso"
    "hold_max": (5, 60, "int"),       # barras máximas en posición
    "min_close_pos": (0.0, 0.9, "float"),  # posición mínima del cierre dentro del rango de la barra
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.rolling(rsi_n, min_periods=rsi_n).mean()
    avg_loss = loss.rolling(rsi_n, min_periods=rsi_n).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss

    rsi = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss == 0 y avg_gain == 0 -> sin movimiento -> RSI neutro
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain == 0.0), 50.0)
    # avg_loss == 0 y avg_gain > 0 -> subida pura -> RSI máximo
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    return rsi


def indicators(df, n_trend, rsi_n, rsi_umbral, hold_max, min_close_pos):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    rsi = _rsi(close, rsi_n)

    lookback = max(2, n_trend // 4)
    # máximo de cierres de las 'lookback' barras PREVIAS (excluye la barra actual)
    recent_high = close.rolling(lookback, min_periods=lookback).max().shift(1)

    rng = (high - low)
    close_position = pd.Series(
        np.where(rng > 0, (close - low) / rng.replace(0, np.nan), 1.0),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "rsi": rsi,
            "recent_high": recent_high,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_trend, rsi_n, rsi_umbral, hold_max, min_close_pos):
    ind = indicators(df, n_trend, rsi_n, rsi_umbral, hold_max, min_close_pos)
    close = df["close"]

    uptrend = close > ind["sma_trend"]
    pullback = ind["rsi"] < rsi_umbral
    not_freefall = ind["close_position"] > min_close_pos

    entry_raw = (uptrend & pullback & not_freefall).fillna(False)

    below_trend = (close < ind["sma_trend"]).fillna(False)
    trend_fail = below_trend & below_trend.shift(1).fillna(False)

    breakout = (close > ind["recent_high"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_raw_vals = entry_raw.to_numpy()
    trend_fail_vals = trend_fail.to_numpy()
    breakout_vals = breakout.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if trend_fail_vals[i] or breakout_vals[i] or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
        else:
            if entry_raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i

    return entries, exits