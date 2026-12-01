import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (-0.03, 0.03, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "atr_n": (3, 20, "int"),
    "med_n": (30, 120, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, ret_umbral, vol_mult, atr_n, med_n):
    session = _session_id(df.index)
    new_session = session.ne(session.shift(1))

    # posición de la barra dentro de la sesión (0 = primera barra)
    bar_pos = new_session.groupby(session).cumsum()
    bar_pos = pd.Series(index=df.index, dtype=float)
    counter = 0
    prev_sess = None
    vals = []
    for s in session:
        if s != prev_sess:
            counter = 0
            prev_sess = s
        else:
            counter += 1
        vals.append(counter)
    bar_pos = pd.Series(vals, index=df.index)

    first_close_session = df["close"].where(bar_pos == 0).groupby(session).transform(
        lambda s: s.ffill()
    )

    # retorno de sesión medido desde la 1a barra cerrada hasta la penúltima barra cerrada,
    # evaluado sobre la barra actual (que se compara contra su barra anterior ya cerrada)
    prev_close = df["close"].shift(1)
    session_ret = (prev_close / first_close_session) - 1.0

    # True Range y su media móvil de atr_n barras (usando datos ya cerrados)
    prev_close_tr = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_tr).abs(),
            (df["low"] - prev_close_tr).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_shifted = atr.shift(1)
    atr_median = atr_shifted.rolling(med_n, min_periods=med_n).median()

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["session_ret"] = session_ret
    out["atr"] = atr_shifted
    out["atr_median"] = atr_median
    out["is_last_bar_of_session"] = new_session.shift(-1).fillna(True).infer_objects(copy=False)
    return out


def generate_signals(df, ret_umbral, vol_mult, atr_n, med_n):
    session = _session_id(df.index)
    new_session = session.ne(session.shift(1))
    new_session.iloc[0] = True

    ind = indicators(df, ret_umbral, vol_mult, atr_n, med_n)

    # última barra de la sesión regular: la barra siguiente pertenece a otra sesión
    next_session = session.shift(-1)
    is_last_bar = (session != next_session)
    is_last_bar.iloc[-1] = False  # no hay sesión siguiente para confirmar

    vol_ok = ind["atr"] <= (vol_mult * ind["atr_median"])
    weak_session = ind["session_ret"] < ret_umbral

    valid = ind["atr"].notna() & ind["atr_median"].notna() & ind["session_ret"].notna()

    entries = is_last_bar & weak_session & vol_ok & valid
    entries = entries.fillna(False)

    # salida: primera barra de la siguiente sesión regular = barra marcada como new_session
    exits = new_session.copy()
    exits.iloc[0] = False
    exits = exits.fillna(False)

    return entries, exits