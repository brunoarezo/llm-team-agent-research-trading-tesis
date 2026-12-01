import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "g": (0.1, 3.0, "float"),
    "hold": (1, 12, "int"),
    "stop_atr_mult": (0.0, 2.0, "float"),
}


def _true_range_atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return tr, atr


def _session_gap(df):
    # Primera barra de cada sesión: aquella cuya fecha (según el índice)
    # difiere de la fecha de la barra inmediatamente anterior. Detección
    # estructural, sin usar información futura ni un umbral de horas ad-hoc.
    dates = pd.Series(df.index.date, index=df.index)
    is_new_session = dates.ne(dates.shift(1))
    prev_close = df["close"].shift(1)
    gap = df["close"] / prev_close - 1.0
    return is_new_session, gap


def indicators(df, atr_n, g, hold, stop_atr_mult):
    tr, atr = _true_range_atr(df, atr_n)
    is_new_session, gap = _session_gap(df)
    gap_threshold = g * atr / df["close"]
    bar_body = df["close"] - df["open"]
    # Nivel de invalidación que aplicaría si la barra actual fuese la
    # reapertura de sesión: depende de stop_atr_mult y de atr_n.
    stop_level = df["low"] - stop_atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["is_new_session"] = is_new_session.astype(int)
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["bar_body"] = bar_body
    out["stop_level"] = stop_level
    return out


def generate_signals(df, atr_n, g, hold, stop_atr_mult):
    tr, atr = _true_range_atr(df, atr_n)
    is_new_session, gap = _session_gap(df)
    gap_threshold = g * atr / df["close"]

    reopening_bar = (
        is_new_session
        & (gap > 0)
        & (gap.abs() > gap_threshold)
        & (df["close"] > df["open"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    lows = df["low"].values
    closes = df["close"].values
    atr_vals = atr.values
    entry_positions = np.flatnonzero(reopening_bar.values)

    for i in entry_positions:
        if np.isnan(atr_vals[i]):
            continue
        entries.iloc[i] = True

        stop_level = lows[i] - stop_atr_mult * atr_vals[i]
        time_exit_pos = min(i + int(hold), n - 1)

        exit_pos = time_exit_pos
        for j in range(i + 1, time_exit_pos + 1):
            if closes[j] < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits