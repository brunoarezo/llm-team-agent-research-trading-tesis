import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "lookback": (30, 300, "int"),
    "compress_pct": (0.05, 0.5, "float"),
    "breakout_n": (5, 40, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, atr_period, lookback, compress_pct, breakout_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    def _pct_rank(window):
        last = window[-1]
        n = len(window) - 1
        if n <= 0:
            return np.nan
        return (window < last).sum() / n

    atr_percentile = atr.rolling(lookback, min_periods=lookback).apply(
        _pct_rank, raw=True
    )

    # Nivel de ruptura y de stop calculados solo con barras previas (shift(1)).
    rolling_high = high.shift(1).rolling(breakout_n, min_periods=breakout_n).max()
    rolling_low = low.shift(1).rolling(breakout_n, min_periods=breakout_n).min()
    vol_mean = volume.shift(1).rolling(breakout_n, min_periods=breakout_n).mean()

    # Barras transcurridas desde el último máximo (proxy causal de "sin avance").
    is_new_high = (high >= high.expanding(min_periods=1).max()).astype(int)
    pos = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    last_high_pos = pos.where(is_new_high == 1).ffill()
    bars_since_high = pos - last_high_pos

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_percentile": atr_percentile,
            "rolling_high": rolling_high,
            "rolling_low": rolling_low,
            "vol_mean": vol_mean,
            "bars_since_high": bars_since_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, lookback, compress_pct, breakout_n, max_hold):
    ind = indicators(df, atr_period, lookback, compress_pct, breakout_n, max_hold)

    close = df["close"]
    volume = df["volume"]

    atr_percentile = ind["atr_percentile"]
    rolling_high = ind["rolling_high"]
    rolling_low = ind["rolling_low"]
    vol_mean = ind["vol_mean"]
    bars_since_high = ind["bars_since_high"]

    # Régimen comprimido evaluado en la barra previa a la ruptura.
    prior_compressed = atr_percentile.shift(1) < compress_pct
    breakout = close > rolling_high
    vol_confirm = volume > vol_mean

    entries = (prior_compressed & breakout & vol_confirm).fillna(False).astype(bool)

    trailing_exit = (close < rolling_low).fillna(False)
    vol_expand_exit = ((atr_percentile > 0.8) & (bars_since_high > 0)).fillna(False)
    time_stop_exit = (bars_since_high >= max_hold).fillna(False)

    exits = (trailing_exit | vol_expand_exit | time_stop_exit).astype(bool)

    return entries, exits