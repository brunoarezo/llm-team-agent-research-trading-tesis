import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_k": (0.15, 0.75, "float"),
    "atr_w": (14, 28, "int"),
    "hold_max": (2, 6, "int"),
}


def _session_prev_high(df):
    # Sesion = dia calendario del indice. Para cada barra, el maximo de high
    # de la sesion ANTERIOR completa (ya cerrada antes de que empiece la
    # sesion en curso). No usa nada de la sesion actual.
    session_id = pd.Series(df.index.date, index=df.index)
    session_high = df["high"].groupby(session_id).transform("max")
    # maximo por sesion, asignado a cada barra de esa sesion
    per_session_max = session_high.groupby(session_id).first()
    # prev_high para la sesion s = per_session_max de la sesion anterior
    prev_high_by_session = per_session_max.shift(1)
    # mapear de vuelta a cada barra segun su sesion
    prev_high = session_id.map(prev_session_lookup(session_id, prev_high_by_session))
    prev_high.index = df.index
    return prev_high


def prev_session_lookup(session_id, prev_high_by_session):
    # session_id es una Series de fechas (una por barra); prev_high_by_session
    # esta indexada por fecha de sesion. Construimos un dict fecha->valor.
    unique_sessions = session_id.drop_duplicates().tolist()
    lookup = {}
    for s in unique_sessions:
        if s in prev_high_by_session.index:
            lookup[s] = prev_high_by_session.loc[s]
        else:
            lookup[s] = np.nan
    return lookup


def _atr(df, atr_w):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR calculado sobre barras CERRADAS hasta t-1: desplazamos la media
    # movil una posicion para que en la barra t solo se use info hasta t-1.
    atr = tr.rolling(window=atr_w, min_periods=atr_w).mean()
    atr = atr.shift(1)
    return atr


def indicators(df, buffer_k, atr_w, hold_max):
    prev_high = _session_prev_high(df)
    atr = _atr(df, atr_w)
    threshold = prev_high + buffer_k * atr
    distance = df["close"] - threshold

    out = pd.DataFrame(index=df.index)
    out["prev_high"] = prev_high
    out["atr"] = atr
    out["threshold"] = threshold
    out["distance"] = distance
    return out


def generate_signals(df, buffer_k, atr_w, hold_max):
    ind = indicators(df, buffer_k, atr_w, hold_max)
    prev_high = ind["prev_high"]
    atr = ind["atr"]
    threshold = ind["threshold"]

    valid = prev_high.notna() & atr.notna()
    close = df["close"]

    raw_breakout = valid & (close >= threshold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    current_session = None
    session_already_entered = False

    session_id = pd.Series(df.index.date, index=df.index)

    close_vals = close.values
    raw_vals = raw_breakout.values
    prev_high_vals = prev_high.values
    atr_vals = atr.values
    session_vals = session_id.values

    stop_mult = 2.0  # fijo por texto, no es parametro libre

    for i in range(n):
        sess = session_vals[i]
        if sess != current_session:
            current_session = sess
            session_already_entered = False

        if in_position:
            bars_held = i - entry_idx
            cur_prev_high = prev_high_vals[i]
            cur_atr = atr_vals[i]
            price = close_vals[i]

            lost_level = (not np.isnan(cur_prev_high)) and (price < cur_prev_high)
            time_stop = bars_held >= hold_max
            hard_stop = (
                entry_price is not None
                and not np.isnan(cur_atr)
                and price <= entry_price - stop_mult * cur_atr
            )

            if lost_level or time_stop or hard_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
            continue

        # no estamos en posicion: evaluar entrada, maximo una por sesion
        if (not session_already_entered) and raw_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            session_already_entered = True

    return entries, exits