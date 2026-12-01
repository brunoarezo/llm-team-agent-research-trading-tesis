import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_min": (0.1, 1.5, "float"),
    "caida_max": (2.0, 6.0, "float"),
    "sma_trend": (10, 100, "int"),
    "barras_sesion": (6, 8, "int"),
}


def _session_id(index):
    return index.normalize()


def _bar_pos_and_open(df):
    sess = _session_id(df.index)
    pos = sess.to_series(index=df.index).groupby(sess).cumcount()
    first_open = df.groupby(sess)["open"].transform("first")
    n_bars = sess.to_series(index=df.index).groupby(sess).transform("size")
    return pos, first_open, n_bars, sess


def indicators(df, caida_min, caida_max, sma_trend, barras_sesion):
    pos, first_open, n_bars, sess = _bar_pos_and_open(df)

    r_dia = df["close"] / first_open - 1.0

    sma = df["close"].rolling(window=sma_trend, min_periods=sma_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["r_dia"] = r_dia
    out["bar_pos"] = pos
    out["n_bars"] = n_bars
    out["sma_trend"] = sma
    out["close_above_sma"] = df["close"] > sma
    return out


def generate_signals(df, caida_min, caida_max, sma_trend, barras_sesion):
    ind = indicators(df, caida_min, caida_max, sma_trend, barras_sesion)

    pos = ind["bar_pos"]
    n_bars = ind["n_bars"]
    r_dia = ind["r_dia"]

    caida_min_frac = caida_min / 100.0
    caida_max_frac = caida_max / 100.0

    # Penultimate bar of the session (evaluated at its close, position from end == 1)
    is_penultimate = (n_bars - pos) == 2
    # Last bar of the session (position from end == 0)
    is_last = (n_bars - pos) == 1

    # Condition evaluated on the penultimate bar's own data (no lookahead),
    # then the resulting signal is shifted forward one bar so the entry
    # actually fires on the OPEN of the next (last) bar.
    r_dia_penult = r_dia.where(is_penultimate)
    trend_penult = ind["close_above_sma"].where(is_penultimate)

    cond_drop = (r_dia_penult < -caida_min_frac) & (r_dia_penult > -caida_max_frac)
    cond_trend = trend_penult.astype(bool)

    signal_on_penult = (cond_drop & cond_trend).fillna(False)

    # Carry the penultimate-bar decision forward to the next bar (the last bar),
    # where the position is actually entered at the open.
    entries_raw = signal_on_penult.shift(1).fillna(False)
    entries = entries_raw & is_last

    exits = is_last

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits