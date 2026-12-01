import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (30, 150, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_umbral": (20.0, 45.0, "float"),
    "rsi_salida": (50.0, 75.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=rsi_n, min_periods=rsi_n).mean()
    avg_loss = loss.rolling(window=rsi_n, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # cuando avg_loss es 0 y avg_gain > 0 -> sobrecompra extrema (rsi=100)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    # cuando avg_gain y avg_loss son ambos 0 -> sin movimiento (rsi=50 neutro)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def indicators(df, sma_larga, rsi_n, rsi_umbral, rsi_salida, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma = close.rolling(window=sma_larga, min_periods=sma_larga).mean()
    rsi = _rsi(close, rsi_n)

    trend_strength = close - sma
    candle_body = close - open_
    prev_candle_body = candle_body.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma
    out["rsi"] = rsi
    out["trend_strength"] = trend_strength
    out["candle_body"] = candle_body
    out["prev_candle_body"] = prev_candle_body
    return out


def generate_signals(df, sma_larga, rsi_n, rsi_umbral, rsi_salida, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_larga, rsi_n, rsi_umbral, rsi_salida, hold_max)
    sma = ind["sma_larga"]
    rsi = ind["rsi"]

    tendencia_alcista = close > sma
    sobreventa = rsi < rsi_umbral
    vela_actual_alcista = close > open_
    vela_previa_bajista = close.shift(1) < open_.shift(1)

    entries = (
        tendencia_alcista
        & sobreventa
        & vela_actual_alcista
        & vela_previa_bajista
    )
    entries = entries.fillna(False).astype(bool)

    exit_rsi = (rsi > rsi_salida).fillna(False)

    trade_id = entries.astype(int).cumsum()
    bars_since_entry = trade_id.groupby(trade_id).cumcount()
    exit_tiempo = (trade_id > 0) & (bars_since_entry >= hold_max)

    exits = (exit_rsi | exit_tiempo) & (trade_id > 0)
    exits = exits.fillna(False).astype(bool)

    return entries, exits