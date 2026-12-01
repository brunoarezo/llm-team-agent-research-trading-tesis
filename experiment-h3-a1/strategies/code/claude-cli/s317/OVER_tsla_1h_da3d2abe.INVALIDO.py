import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_caida": (0.5, 4.0, "float"),
    "n_reg": (5, 60, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _last_bar_of_session_mask(index):
    sess = _session_id(index)
    return sess.ne(sess.shift(-1)).fillna(True)


def _first_bar_of_session_mask(index):
    sess = _session_id(index)
    return sess.ne(sess.shift(1)).fillna(True)


def indicators(df, n_atr, k_caida, n_reg):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_last_bar = _last_bar_of_session_mask(df.index)
    is_first_bar = _first_bar_of_session_mask(df.index)

    sess = _session_id(df.index)
    sess_open = close.groupby(sess).transform("first").where(is_first_bar).ffill()
    session_close = close.where(is_last_bar).ffill()
    session_return = (session_close / sess_open) - 1.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_at_close = atr.where(is_last_bar).ffill()

    sma_reg = session_close.rolling(n_reg, min_periods=n_reg).mean()

    caida_ok = session_return > (-k_caida * (atr_at_close / sess_open))
    tendencia_ok = session_close > sma_reg

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "atr": atr_at_close,
            "session_close": session_close,
            "sma_reg": sma_reg,
            "caida_ok": caida_ok.astype(float),
            "tendencia_ok": tendencia_ok.astype(float),
            "is_last_bar": is_last_bar.astype(float),
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_caida, n_reg):
    ind = indicators(df, n_atr, k_caida, n_reg)

    is_last_bar = ind["is_last_bar"].astype(bool)
    is_first_bar = ind["is_first_bar"].astype(bool)

    condicion = ind["caida_ok"].astype(bool) & ind["tendencia_ok"].astype(bool)

    entries = is_last_bar & condicion
    entries = entries.fillna(False)

    exits = is_first_bar.shift(1).fillna(False) & entries.shift(1).fillna(False)
    # La salida ocurre en la primera barra de la sesión siguiente, siempre que
    # se haya entrado en la barra previa (última de la sesión anterior).
    exits = is_first_bar & entries.shift(1).fillna(False)
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)