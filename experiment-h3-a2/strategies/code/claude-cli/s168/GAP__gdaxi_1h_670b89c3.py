import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "gap_k": (0.5, 3.0, "float"),
    "trend_n": (10, 60, "int"),
    "hold_bars": (2, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _first_bar_of_session_mask(index):
    sess = _session_id(index)
    return sess.ne(sess.shift(1)).fillna(True)


def indicators(df, atr_n, gap_k, trend_n, hold_bars):
    close = df["close"]
    open_ = df["open"]

    is_first = _first_bar_of_session_mask(df.index)

    # retorno log de barra a barra (usa solo close actual y anterior, cerrados)
    log_ret = np.log(close) - np.log(close.shift(1))

    # sigma de los retornos horarios previos (excluye la barra actual)
    sigma = log_ret.shift(1).rolling(atr_n, min_periods=atr_n).std()

    # hueco: log(open actual) - log(close anterior), solo tiene sentido en la
    # primera barra de sesión, pero se calcula para todas las barras (con
    # datos ya conocidos en el momento de abrir esa barra)
    gap = np.log(open_) - np.log(close.shift(1))

    G = gap / sigma
    G = G.where(is_first)

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["gap"] = gap
    out["G"] = G
    out["trend_ma"] = trend_ma
    out["above_trend"] = close > trend_ma
    return out


def generate_signals(df, atr_n, gap_k, trend_n, hold_bars):
    ind = indicators(df, atr_n, gap_k, trend_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    G = ind["G"]
    above_trend = ind["above_trend"]

    valid_entry = (G <= -gap_k) & above_trend & G.notna()

    entry_positions = np.flatnonzero(valid_entry.to_numpy())

    in_position_until = -1
    for pos in entry_positions:
        if pos <= in_position_until:
            # ya hay una posición abierta (solape improbable, pero se evita)
            continue
        entries.iloc[pos] = True
        exit_pos = min(pos + hold_bars, n - 1)
        exits.iloc[exit_pos] = True
        in_position_until = exit_pos

    return entries, exits