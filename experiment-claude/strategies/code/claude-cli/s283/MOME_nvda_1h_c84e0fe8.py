import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.003, 0.02, "float"),
    "gap_max": (0.02, 0.06, "float"),
    "sma_n": (30, 80, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    return index.normalize()


def _session_first_bar_mask(index):
    sess = _session_id(index)
    return sess != sess.to_series().shift(1).values


def _prev_session_close(df, sess):
    # último close de cada sesión, propagado a la sesión siguiente
    last_close_per_session = df["close"].groupby(sess).transform("last")
    sess_series = pd.Series(sess, index=df.index)
    unique_sessions = sess_series.drop_duplicates()
    last_close_by_session = last_close_per_session.groupby(sess).last()
    prev_close_by_session = last_close_by_session.shift(1)
    prev_close = sess_series.map(prev_close_by_session)
    return prev_close


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, gap_min, gap_max, sma_n, hold_bars, stop_atr):
    sess = _session_id(df.index)
    is_first_bar = pd.Series(_session_first_bar_mask(df.index), index=df.index)

    prev_close = _prev_session_close(df, sess)

    gap = df["open"] / prev_close - 1.0

    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()
    sma_prev = sma.shift(1)

    above_sma = prev_close > sma_prev

    atr = _atr(df, 14)

    bar_in_session = pd.Series(np.arange(len(df)), index=df.index)
    bar_in_session = bar_in_session - bar_in_session.groupby(sess).transform("first")

    out = pd.DataFrame({
        "gap": gap,
        "prev_close": prev_close,
        "sma": sma,
        "above_sma": above_sma.astype(float),
        "atr": atr,
        "is_first_bar": is_first_bar.astype(float),
        "bar_in_session": bar_in_session,
    }, index=df.index)

    return out


def generate_signals(df, gap_min, gap_max, sma_n, hold_bars, stop_atr):
    ind = indicators(df, gap_min, gap_max, sma_n, hold_bars, stop_atr)
    sess = _session_id(df.index)

    is_first_bar = ind["is_first_bar"] > 0.5
    gap_ok = (ind["gap"] >= gap_min) & (ind["gap"] <= gap_max)
    trend_ok = ind["above_sma"] > 0.5

    entries = is_first_bar & gap_ok & trend_ok
    entries = entries.fillna(False)

    # nivel de stop fijado en la barra de entrada: open de la sesión - stop_atr*ATR
    entry_stop_level = df["open"] - stop_atr * ind["atr"]
    entry_stop_level = entry_stop_level.where(entries).groupby(sess).ffill()

    # último bar de cada sesión (salida por tiempo/fin de sesión)
    bar_pos = ind["bar_in_session"]
    session_last_idx = bar_pos.groupby(sess).transform("max")
    is_last_bar = bar_pos == session_last_idx

    # bars transcurridas desde la entrada dentro de la sesión (para hold_bars)
    entry_bar_pos = bar_pos.where(entries).groupby(sess).ffill()
    bars_since_entry = bar_pos - entry_bar_pos
    in_position_zone = entry_bar_pos.notna() & (bar_pos >= entry_bar_pos)

    hold_exit = in_position_zone & (bars_since_entry >= hold_bars)
    time_exit = in_position_zone & is_last_bar

    stop_exit = in_position_zone & entry_stop_level.notna() & (df["close"] < entry_stop_level)

    exits = (hold_exit | time_exit | stop_exit) & ~entries
    exits = exits.fillna(False)

    return entries, exits