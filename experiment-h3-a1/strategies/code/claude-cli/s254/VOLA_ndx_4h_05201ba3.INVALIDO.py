import pandas as pd
import numpy as np


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_thr": (0.3, 1.0, "float"),
    "k_bars": (3, 20, "int"),
    "trail_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, comp_thr, k_bars, trail_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    atr_safe = atr.replace(0.0, np.nan)
    rango_norm = (high - low) / atr_safe

    compressed = rango_norm < comp_thr

    # Compresion activa: K barras consecutivas comprimidas, todas ANTERIORES
    # a la barra actual (shift(1) antes del rolling excluye la barra t).
    compression_active = compressed.shift(1).rolling(k_bars).sum() == k_bars

    # Techo del rango comprimido: max de high en [t-K .. t-1], excluyendo t.
    range_high_k = high.shift(1).rolling(k_bars).max()

    bar_range = (high - low).replace(0.0, np.nan)
    upper_third_level = low + (2.0 / 3.0) * bar_range
    close_upper_third = close >= upper_third_level

    breakout = close > range_high_k

    raw_entries = (
        compression_active.fillna(False)
        & breakout.fillna(False)
        & close_upper_third.fillna(False)
    )

    idx = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    entry_marker = pd.Series(
        np.where(raw_entries.values, idx.values, np.nan), index=df.index
    )
    last_entry_idx = entry_marker.ffill()
    bars_since_entry = idx - last_entry_idx

    trail_low = low.shift(1).rolling(trail_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_norm"] = rango_norm
    out["compression_active"] = compression_active.astype(float)
    out["range_high_k"] = range_high_k
    out["upper_third_level"] = upper_third_level
    out["breakout"] = breakout.astype(float)
    out["trail_low"] = trail_low
    out["bars_since_entry"] = bars_since_entry
    return out


def generate_signals(df, atr_n, comp_thr, k_bars, trail_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_safe = atr.replace(0.0, np.nan)
    rango_norm = (high - low) / atr_safe

    compressed = rango_norm < comp_thr
    compression_active = compressed.shift(1).rolling(k_bars).sum() == k_bars

    range_high_k = high.shift(1).rolling(k_bars).max()

    bar_range = (high - low).replace(0.0, np.nan)
    upper_third_level = low + (2.0 / 3.0) * bar_range
    close_upper_third = close >= upper_third_level

    breakout = close > range_high_k

    entries = (
        compression_active.fillna(False)
        & breakout.fillna(False)
        & close_upper_third.fillna(False)
    )

    idx = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    entry_marker = pd.Series(
        np.where(entries.values, idx.values, np.nan), index=df.index
    )
    last_entry_idx = entry_marker.ffill()
    have_entry = last_entry_idx.notna()
    bars_since_entry = idx - last_entry_idx

    trail_low = low.shift(1).rolling(trail_n).min()

    exit_trail = close < trail_low
    exit_failed_breakout = close < range_high_k
    exit_hold = have_entry & (bars_since_entry >= hold_max)

    exits = (
        exit_trail.fillna(False)
        | exit_failed_breakout.fillna(False)
        | exit_hold.fillna(False)
    )

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits