import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "mult_vol": (1.2, 3.5, "float"),
    "mult_rango": (0.8, 2.5, "float"),
    "sma_salida": (10, 40, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, lookback, mult_vol, mult_rango, sma_salida, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Minimo del rango previo (excluye la barra actual)
    min_low_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # Actividad de tics: SMA de volumen de 50 barras previas (excluye la actual)
    sma_vol = volume.shift(1).rolling(window=50, min_periods=50).mean()

    # ATR(14) previo (excluye la actual)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean().shift(1)

    rango_barra = high - low

    sma_close_salida = close.rolling(window=sma_salida, min_periods=sma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["min_low_prev"] = min_low_prev
    out["sma_vol"] = sma_vol
    out["atr14_prev"] = atr14
    out["rango_barra"] = rango_barra
    out["sma_close_salida"] = sma_close_salida
    out["volume"] = volume
    out["low"] = low
    out["close"] = close

    return out


def generate_signals(df, lookback, mult_vol, mult_rango, sma_salida, hold_bars):
    ind = indicators(df, lookback, mult_vol, mult_rango, sma_salida, hold_bars)

    min_low_prev = ind["min_low_prev"]
    sma_vol = ind["sma_vol"]
    atr14_prev = ind["atr14_prev"]
    rango_barra = ind["rango_barra"]
    sma_close_salida = ind["sma_close_salida"]
    volume = ind["volume"]
    low = ind["low"]
    close = ind["close"]

    valid = min_low_prev.notna() & sma_vol.notna() & atr14_prev.notna()

    barrido = (low < min_low_prev) & (close > min_low_prev)
    expansion_vol = volume > (mult_vol * sma_vol)
    evento_rango = rango_barra > (mult_rango * atr14_prev)

    entries = (barrido & expansion_vol & evento_rango & valid).fillna(False)

    # Salida por recuperacion de la media corta
    exit_sma = (close > sma_close_salida).fillna(False)

    # Salida por tiempo: hold_bars barras tras cada entrada, sin mirar al futuro.
    n = len(df)
    exit_time = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exit_time.iloc[exit_positions] = True

    exits = (exit_sma | exit_time).fillna(False)

    return entries, exits