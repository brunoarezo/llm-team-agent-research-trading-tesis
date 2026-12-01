import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 2.5, "float"),
    "atr_win": (5, 30, "int"),
    "trend_win": (10, 60, "int"),
}


def _session_id(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, k_gap, atr_win, trend_win):
    sess = _session_id(df)
    is_first = sess.ne(sess.shift(1))
    is_first.iloc[0] = True

    prev_close = df["close"].shift(1)
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - prev_close).abs()
    low_pc = (df["low"] - prev_close).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()
    atr_rel = atr / df["close"]

    # close de la última barra de la sesión previa, propagado a toda la sesión actual
    last_close_prev_session = df["close"].where(is_first.shift(-1).fillna(False).astype(bool))
    # el valor anterior a is_first (última barra de sesión) se toma con shift(1) sobre la marca "next is first"
    next_is_first = is_first.shift(-1)
    next_is_first.iloc[-1] = True
    prev_session_last_close = df["close"].where(next_is_first)
    prev_session_last_close = prev_session_last_close.ffill().shift(1)
    # en la primera barra de la sesión, este valor (ya con shift) es el close de la última barra de la sesión anterior
    prev_session_last_close = prev_session_last_close.where(is_first).ffill()

    first_open = df["open"].where(is_first).ffill()
    first_close = df["close"].where(is_first).ffill()
    first_low = df["low"].where(is_first).ffill()

    gap = (first_open / prev_session_last_close) - 1.0

    trend_ma = df["close"].rolling(trend_win, min_periods=trend_win).mean()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first
    out["atr_rel"] = atr_rel
    out["gap"] = gap
    out["prev_session_last_close"] = prev_session_last_close
    out["first_open"] = first_open
    out["first_close"] = first_close
    out["first_low"] = first_low
    out["trend_ma"] = trend_ma
    out["gap_threshold"] = -k_gap * atr_rel
    return out


def generate_signals(df, k_gap, atr_win, trend_win):
    ind = indicators(df, k_gap, atr_win, trend_win)
    sess = _session_id(df)
    is_first = ind["is_first_bar"]
    is_last = is_first.shift(-1)
    is_last.iloc[-1] = True
    is_last = is_last.astype(bool)

    gap_cond = ind["gap"] <= ind["gap_threshold"]
    confirm_cond = df["close"] > df["open"]
    regime_cond = df["close"] > ind["trend_ma"]

    entries = is_first & gap_cond & confirm_cond & regime_cond
    entries = entries.fillna(False)

    # Propagar el objetivo (close de la última barra de la sesión previa) y el low de la primera barra
    # a toda la sesión para poder evaluar la salida barra a barra dentro de la sesión.
    target_close = ind["prev_session_last_close"].where(is_first).ffill()
    invalidation_low = ind["first_low"].where(is_first).ffill()

    entered_session = pd.Series(np.nan, index=df.index, dtype=float)
    entered_session[entries] = 1.0
    entered_session = entered_session.ffill().fillna(0.0).astype(bool)
    # solo dentro de la misma sesión en la que se activó la entrada
    session_of_entry = sess.where(entries).ffill()
    same_session = sess.eq(session_of_entry)
    active = entered_session & same_session

    hit_target = active & (df["close"] >= target_close)
    hit_invalid = active & (df["close"] <= invalidation_low)
    forced_exit = active & is_last

    exits = (hit_target | hit_invalid | forced_exit).fillna(False)

    return entries, exits