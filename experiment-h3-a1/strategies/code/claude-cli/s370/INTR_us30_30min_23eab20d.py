import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pos_thr": (0.10, 0.50, "float"),
    "range_mult": (0.50, 2.50, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_period": (5, 30, "int"),
}

_EPS = 1e-9


def _session_id(df):
    # Una sesion = un dia de calendario del indice (no usa precios, solo fechas ya conocidas)
    return pd.Series(df.index.date, index=df.index)


def _first_bar_stats(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR calculado solo con barras estrictamente anteriores a la actual (causal)
    atr_prev = atr.shift(1)

    session = _session_id(df)
    bar_num = session.groupby(session).cumcount()
    bar_num.index = df.index

    # "first" dentro de cada grupo siempre corresponde a la barra 0 de esa sesion,
    # que es cronologicamente anterior (o igual) a cualquier otra barra del grupo -> causal
    open0 = df.groupby(session)["open"].transform("first")
    high0 = df.groupby(session)["high"].transform("first")
    low0 = df.groupby(session)["low"].transform("first")
    close0 = df.groupby(session)["close"].transform("first")
    atr0 = atr_prev.groupby(session).transform("first")

    range0 = high0 - low0
    pos0 = (close0 - low0) / (range0 + _EPS)
    range_atr_ratio = range0 / (atr0 + _EPS)

    return pd.DataFrame(
        {
            "session": session,
            "bar_num": bar_num,
            "open0": open0,
            "high0": high0,
            "low0": low0,
            "close0": close0,
            "range0": range0,
            "pos0": pos0,
            "atr0": atr0,
            "range_atr_ratio": range_atr_ratio,
        },
        index=df.index,
    )


def indicators(df, pos_thr, range_mult, hold_bars, atr_period):
    stats = _first_bar_stats(df, atr_period)

    entry_candidate = (
        (stats["bar_num"] == 1)
        & (stats["pos0"] < pos_thr)
        & (stats["range_atr_ratio"] >= range_mult)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = stats["bar_num"]
    out["pos_first_bar"] = stats["pos0"]
    out["range_first_bar"] = stats["range0"]
    out["atr_prev_session"] = stats["atr0"]
    out["range_atr_ratio"] = stats["range_atr_ratio"]
    out["high_first_bar"] = stats["high0"]
    out["entry_candidate"] = entry_candidate.astype(float)
    return out


def generate_signals(df, pos_thr, range_mult, hold_bars, atr_period):
    stats = _first_bar_stats(df, atr_period)
    bar_num = stats["bar_num"]
    session = stats["session"]

    entry_signal = (
        (bar_num == 1)
        & (stats["pos0"] < pos_thr)
        & (stats["range_atr_ratio"] >= range_mult)
    ).fillna(False)

    entries = entry_signal.copy()

    # Flag causal: indica si ya hubo entrada en esta sesion hasta la barra actual (incluida)
    entered_flag = entry_signal.groupby(session).cummax().fillna(False)

    bars_since_entry = bar_num - 1  # la entrada siempre ocurre en bar_num == 1

    hold_exit = entered_flag & (bars_since_entry >= hold_bars)
    breakout_exit = entered_flag & (df["high"] >= stats["high0"]) & (bar_num >= 1)

    # Fin forzado de sesion: ultima barra observada de cada dia (estructura de calendario,
    # no informacion de precio futura)
    last_bar_num = bar_num.groupby(session).transform("max")
    session_end_exit = entered_flag & (bar_num == last_bar_num)

    exits = (hold_exit | breakout_exit | session_end_exit).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits