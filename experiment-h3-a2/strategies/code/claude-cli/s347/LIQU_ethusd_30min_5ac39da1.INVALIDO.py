import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "drop_atr": (0.3, 2.5, "float"),
    "hold_max": (4, 40, "int"),
}

_VOL_SMA_WIN = 96
_ATR_WIN = 48


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, lookback, vol_mult, drop_atr, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rolling_min_low = low.rolling(lookback, min_periods=lookback).min()
    vol_sma = volume.rolling(_VOL_SMA_WIN, min_periods=_VOL_SMA_WIN).mean()
    atr = _atr(df, _ATR_WIN)

    body_atr = (close - open_) / atr.replace(0, np.nan)
    mid = (high + low) / 2.0

    # Barra de cascada: mínimo del lookback, volumen anómalo, caída fuerte en ATR.
    cascade = (
        (low <= rolling_min_low)
        & (volume > vol_mult * vol_sma)
        & (body_atr < -drop_atr)
    )

    # Nivel de referencia de la última cascada observada (solo datos pasados: ffill causal).
    cascade_high_ff = high.where(cascade).ffill()
    cascade_low_ff = low.where(cascade).ffill()

    out = pd.DataFrame(
        {
            "rolling_min_low": rolling_min_low,
            "vol_sma": vol_sma,
            "atr": atr,
            "body_atr": body_atr,
            "mid": mid,
            "cascade": cascade.astype(float),
            "cascade_high_ff": cascade_high_ff,
            "cascade_low_ff": cascade_low_ff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_mult, drop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    open_ = df["open"]

    rolling_min_low = low.rolling(lookback, min_periods=lookback).min()
    vol_sma = volume.rolling(_VOL_SMA_WIN, min_periods=_VOL_SMA_WIN).mean()
    atr = _atr(df, _ATR_WIN)
    body_atr = (close - open_) / atr.replace(0, np.nan)
    mid = (high + low) / 2.0

    # (1) Barra de cascada en t-1.
    cascade = (
        (low <= rolling_min_low)
        & (volume > vol_mult * vol_sma)
        & (body_atr < -drop_atr)
    )
    cascade_prev = cascade.shift(1).fillna(False)
    low_prev = low.shift(1)
    close_prev = close.shift(1)

    # (2) Agotamiento confirmado en t, sin perforar el mínimo de la cascada.
    exhaustion = (
        (close > close_prev)
        & (close > mid)
        & (low >= low_prev)
    )

    entries = (cascade_prev & exhaustion).fillna(False)

    # Nivel de referencia de la cascada vigente, propagado solo con información pasada.
    cascade_high_ff = high.where(cascade).ffill()
    cascade_low_ff = low.where(cascade).ffill()

    # Barras transcurridas desde la última entrada (solo pasado: ffill del índice de entrada).
    position = np.arange(len(df))
    entry_idx = pd.Series(np.where(entries.values, position, np.nan), index=df.index).ffill()
    bars_since_entry = position - entry_idx.values
    hold_exit = pd.Series(bars_since_entry >= hold_max, index=df.index) & entry_idx.notna()

    exit_recover = close >= cascade_high_ff
    exit_continue = close < cascade_low_ff

    exits = (exit_recover | exit_continue | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits