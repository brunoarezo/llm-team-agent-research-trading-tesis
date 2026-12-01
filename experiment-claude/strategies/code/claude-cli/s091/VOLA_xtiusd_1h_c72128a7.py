import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "lookback": (60, 400, "int"),
    "q_low": (0.15, 0.45, "float"),
    "k_sigma": (1.2, 3.5, "float"),
    "vol_n": (20, 120, "int"),
}


def indicators(df, atr_n, lookback, q_low, k_sigma, vol_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    # percentil rolling causal del ATR previo (sin mirar al futuro)
    atr_pct_thresh = atr_prev.rolling(lookback, min_periods=lookback).quantile(q_low)
    compression = atr_prev < atr_pct_thresh

    r = (close - prev_close) / atr_prev

    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = volume / vol_median

    out = pd.DataFrame({
        "atr": atr,
        "atr_prev": atr_prev,
        "atr_pct_thresh": atr_pct_thresh,
        "compression": compression.astype(float),
        "r": r,
        "close_pos": close_pos,
        "vol_ratio": vol_ratio,
    }, index=df.index)

    return out


def generate_signals(df, atr_n, lookback, q_low, k_sigma, vol_n):
    ind = indicators(df, atr_n, lookback, q_low, k_sigma, vol_n)

    compression_ok = ind["compression"] == 1.0
    expansion_ok = ind["r"] > k_sigma
    close_pos_ok = ind["close_pos"] > 0.66
    volume_ok = ind["vol_ratio"] > 1.0

    trigger = compression_ok & expansion_ok & close_pos_ok & volume_ok
    trigger = trigger.fillna(False)

    # La señal se calcula con datos de la barra cerrada; la ejecución real
    # (apertura de la barra siguiente) la resuelve el motor de backtest al
    # desplazar la ejecución de la señal un paso, no se hace aquí.
    entries = trigger

    exit_ma = df["close"].ewm(span=max(atr_n, 10), adjust=False).mean()
    stop_atr = 2.0
    hold_max = 40

    close = df["close"]
    atr_at_entry = ind["atr_prev"].where(entries)
    entry_price = close.where(entries)

    entry_price_ffill = entry_price.ffill()
    atr_entry_ffill = atr_at_entry.ffill()

    # numerar barras desde la última entrada para controlar hold_max
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx

    stop_hit = close < (entry_price_ffill - stop_atr * atr_entry_ffill)
    ma_exit = close < exit_ma
    time_exit = bars_since_entry >= hold_max

    exits = (stop_hit | ma_exit | time_exit) & entry_idx.notna()
    exits = exits.fillna(False)

    return entries, exits