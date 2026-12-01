import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "window_bars": (4, 24, "int"),
    "tick_mult": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
}


def _session_context(df, or_bars, window_bars):
    day = df.index.normalize()
    bar_idx = df.groupby(day).cumcount()
    day_size = bar_idx.groupby(day).transform("max")

    # nº de barras de rango de apertura realmente disponibles ese día
    or_bars_eff = np.minimum(or_bars, day_size + 1)

    in_or = bar_idx < or_bars_eff
    high_in_or = df["high"].where(in_or)
    low_in_or = df["low"].where(in_or)

    or_high = high_in_or.groupby(day).transform("max")
    or_low = low_in_or.groupby(day).transform("min")

    # el rango solo queda "cerrado y materializado" a partir de la barra
    # siguiente al final del periodo de apertura: se oculta mientras se forma
    or_high = or_high.mask(bar_idx < or_bars_eff)
    or_low = or_low.mask(bar_idx < or_bars_eff)

    last_window_idx = np.minimum(or_bars_eff + window_bars - 1, day_size)

    return bar_idx, day_size, or_bars_eff, or_high, or_low, last_window_idx, day


def indicators(df, or_bars, window_bars, tick_mult, vol_n):
    bar_idx, day_size, or_bars_eff, or_high, or_low, last_window_idx, day = _session_context(
        df, or_bars, window_bars
    )

    vol_ma = df["volume"].shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / vol_ma

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = bar_idx
    out["or_bars_eff"] = or_bars_eff
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["last_window_idx"] = last_window_idx
    out["day_size"] = day_size
    return out


def generate_signals(df, or_bars, window_bars, tick_mult, vol_n):
    ind = indicators(df, or_bars, window_bars, tick_mult, vol_n)

    bar_idx = ind["bar_idx"]
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    vol_ratio = ind["vol_ratio"]
    last_window_idx = ind["last_window_idx"]
    day_size = ind["day_size"]
    day = df.index.normalize()

    range_ready = or_high.notna() & or_low.notna()
    within_window = bar_idx <= last_window_idx

    breakout_cond = (
        range_ready
        & within_window
        & (df["close"] > or_high)
        & vol_ratio.notna()
        & (vol_ratio > tick_mult)
    )

    # una sola entrada por día: solo la primera barra que cumple la condición
    cum_hits = breakout_cond.groupby(day).cumsum()
    entries = breakout_cond & (cum_hits == 1)

    breakdown_cond = range_ready & (df["close"] < or_low)
    forced_exit = bar_idx >= last_window_idx
    end_of_session = bar_idx >= day_size

    exits = breakdown_cond | forced_exit | end_of_session

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits