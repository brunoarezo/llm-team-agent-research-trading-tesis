import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, k, atr_n, vol_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    price_change = close.diff()
    vol_median = volume.rolling(96, min_periods=96).median()
    range_ = (high - low).replace(0, np.nan)
    close_pos = (close - low) / range_

    out = pd.DataFrame(
        {
            "price_change": price_change,
            "atr": atr,
            "vol_median": vol_median,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_n, vol_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, k, atr_n, vol_mult, vol_mult if False else vol_mult, stop_atr) if False else None

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    price_change = close.diff()
    vol_median = volume.rolling(96, min_periods=96).median()
    range_prev = (high.shift(1) - low.shift(1))
    close_pos_prev = (close.shift(1) - low.shift(1))

    # Condiciones evaluadas sobre la "barra señal" = bar t-1, usando ATR
    # medido con datos hasta t-2 ("la barra anterior a esa"), en UNIDADES
    # DE PRECIO (no de retorno porcentual) para que sean comparables con ATR.
    crash_cond = price_change.shift(1) <= -k * atr.shift(2)
    vol_cond = volume.shift(1) >= vol_mult * vol_median.shift(1)
    quartile_cond = close_pos_prev <= 0.25 * range_prev

    entries = (crash_cond & vol_cond & quartile_cond).fillna(False)

    # --- Salidas ---
    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = idx_arr - entry_idx.values

    target_level = high.where(entries).ffill()
    stop_level = (low.shift(1) - stop_atr * atr.shift(2)).where(entries).ffill()

    exits = (
        (close > target_level)
        | (pd.Series(bars_since_entry, index=df.index) >= hold_max)
        | (close < stop_level)
    )
    exits = exits.fillna(False)
    exits = exits & entry_idx.notna()

    return entries, exits