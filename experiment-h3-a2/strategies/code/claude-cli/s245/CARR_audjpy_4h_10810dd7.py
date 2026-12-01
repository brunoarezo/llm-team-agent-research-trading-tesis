import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (40, 160, "int"),
    "n_fast": (8, 40, "int"),
    "n_slope": (8, 50, "int"),
    "k_pullback": (4, 24, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, n_slow, n_fast, n_slope, k_pullback, hold_max):
    close = df["close"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()
    slope_slow = sma_slow - sma_slow.shift(n_slope)
    rolling_min_k = close.rolling(k_pullback).min()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["slope_slow"] = slope_slow
    out["rolling_min_k"] = rolling_min_k
    return out


def generate_signals(df, n_slow, n_fast, n_slope, k_pullback, hold_max):
    close = df["close"]
    n = len(df)

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()
    slope_slow = sma_slow - sma_slow.shift(n_slope)
    rolling_min_k = close.rolling(k_pullback).min()

    regime_ok = (close > sma_slow) & (slope_slow > 0)

    cross_down_fast = (close < sma_fast) & (close.shift(1) >= sma_fast.shift(1))
    at_pullback_low = close <= rolling_min_k

    entries = regime_ok & (cross_down_fast | at_pullback_low)
    entries = entries.fillna(False)

    # Precio de entrada vigente (último valor de cierre en el que se abrió
    # posición), propagado solo hacia adelante -> no usa información futura.
    entry_price = close.where(entries).ffill()

    # Barras transcurridas desde la última entrada, mismo principio de ffill.
    positions = np.arange(n)
    last_entry_pos = pd.Series(
        np.where(entries.values, positions, np.nan), index=df.index
    ).ffill()
    bars_since_entry = positions - last_entry_pos.values
    have_entry = ~np.isnan(last_entry_pos.values)

    exit_regime = close < sma_slow
    exit_recovery = (close > sma_fast) & (close > entry_price)
    exit_time = pd.Series(have_entry & (bars_since_entry >= hold_max), index=df.index)

    exits = exit_regime.fillna(False) | exit_recovery.fillna(False) | exit_time.fillna(False)

    return entries, exits