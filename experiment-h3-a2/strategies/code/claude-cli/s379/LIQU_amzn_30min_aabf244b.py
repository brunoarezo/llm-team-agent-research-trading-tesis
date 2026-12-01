import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (5, 30, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_window": (50, 150, "int"),
}


def indicators(df, n_bars, drop_mult, vol_mult, vol_window):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_window, min_periods=vol_window).std()

    vol_avg = volume.rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_avg

    session_date = df.index.normalize()
    session_change = pd.Series(session_date, index=df.index).ne(
        pd.Series(session_date, index=df.index).shift(1)
    )
    session_id = session_change.cumsum()

    # Mínimo de las N barras previas de la MISMA sesión (sin incluir la actual)
    low_shift1 = df["low"].shift(1)
    high_shift1 = df["high"].shift(1)

    def _roll_min_session(s):
        return s.groupby(session_id).rolling(n_bars, min_periods=1).min().reset_index(level=0, drop=True)

    def _roll_max_session(s):
        return s.groupby(session_id).rolling(n_bars, min_periods=1).max().reset_index(level=0, drop=True)

    prior_n_low = _roll_min_session(low_shift1)
    prior_n_high = _roll_max_session(high_shift1)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_ratio"] = vol_ratio
    out["prior_n_low"] = prior_n_low
    out["prior_n_high"] = prior_n_high
    out["session_id"] = session_id
    return out


def generate_signals(df, n_bars, drop_mult, vol_mult, vol_window):
    ind = indicators(df, n_bars, drop_mult, vol_mult, vol_window)

    close = df["close"]
    session_id = ind["session_id"]

    drop_condition = close < ind["prior_n_low"]
    shock_condition = ind["ret"] < (-drop_mult * ind["ret_std"])
    volume_condition = ind["vol_ratio"] > vol_mult

    entries = drop_condition & shock_condition & volume_condition
    entries = entries.fillna(False)

    # Salida 1: recuperación del máximo previo a la entrada
    recovery_exit = (close >= ind["prior_n_high"]).fillna(False)

    # Salida 2: última barra de la sesión (cierre de subasta)
    is_last_of_session = session_id.ne(session_id.shift(-1).fillna(session_id.iloc[-1] + 1)) if len(session_id) > 0 else pd.Series(False, index=df.index)
    # Construcción segura sin usar shift(-1): comparamos con el id de la próxima barra conocida solo hasta la actual
    next_session_id = session_id.shift(-1)
    is_last_of_session = (next_session_id != session_id)
    is_last_of_session = is_last_of_session.fillna(True)

    exits = (recovery_exit | is_last_of_session).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits