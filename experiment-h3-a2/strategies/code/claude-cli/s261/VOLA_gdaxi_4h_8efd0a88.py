import numpy as np
import pandas as pd

PARAM_SPACE = {
    "bb_n": (10, 40, "int"),
    "pct_sq": (5.0, 40.0, "float"),
    "lookback": (50, 250, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, bb_n, pct_sq, lookback, stop_atr, max_hold):
    bb_n = int(bb_n)
    lookback = int(lookback)
    max_hold = int(max_hold)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(bb_n, min_periods=bb_n).mean()
    std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    upper = sma + 2.0 * std
    lower = sma - 2.0 * std
    bb_width = (upper - lower) / sma

    bb_width_pct_rank = bb_width.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    squeeze = bb_width_pct_rank <= pct_sq

    prev_high = high.rolling(bb_n, min_periods=bb_n).max().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["upper"] = upper
    out["lower"] = lower
    out["bb_width"] = bb_width
    out["bb_width_pct_rank"] = bb_width_pct_rank
    out["squeeze"] = squeeze.astype(float)
    out["prev_high"] = prev_high
    out["atr"] = atr

    return out


def generate_signals(df, bb_n, pct_sq, lookback, stop_atr, max_hold):
    bb_n = int(bb_n)
    lookback = int(lookback)
    max_hold = int(max_hold)

    ind = indicators(df, bb_n, pct_sq, lookback, stop_atr, max_hold)
    close = df["close"]

    squeeze_active = ind["squeeze"].fillna(0).astype(bool)
    # La compresión debe haber estado activa en la barra previa (evita mirar
    # el propio cierre de ruptura como parte de la condición de squeeze).
    squeeze_prev = squeeze_active.shift(1).fillna(False)

    breakout = close > ind["prev_high"]

    entries = (squeeze_prev & breakout).fillna(False)

    below_mid = close < ind["sma"]

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    stop_level = entry_price - stop_atr * entry_atr
    stop_hit = close < stop_level

    # Barras transcurridas desde la última entrada, para la salida por tiempo.
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    time_exit = bars_since_entry >= max_hold

    exits = (below_mid | stop_hit | time_exit).fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits