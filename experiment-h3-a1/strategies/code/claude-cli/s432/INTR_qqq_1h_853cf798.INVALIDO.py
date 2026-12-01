import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "move_threshold_atr": (0.25, 2.0, "float"),
    "entry_bar_from_close": (1, 3, "int"),
    "atr_len": (10, 30, "int"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def _session_bar_position(session_id):
    # Número de barra dentro de la sesión (0 = primera barra del día)
    return session_id.groupby(session_id).cumcount()


def _atr(df, atr_len):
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
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, move_threshold_atr, entry_bar_from_close, atr_len):
    session_id = _session_id(df)

    # ATR calculado solo con datos anteriores a la sesión en curso:
    # se calcula el ATR normal y se toma el último valor disponible
    # ANTES del inicio de cada sesión (shift(1) ya evita usar la barra actual,
    # y además fijamos el valor de ATR al que tenía la sesión anterior).
    atr_raw = _atr(df, atr_len)
    # Valor de ATR vigente al cierre de la sesión previa: se toma el ATR
    # de la última barra de cada sesión y se propaga hacia adelante,
    # de modo que durante la sesión actual se usa el ATR "pre-sesión".
    bar_pos = _session_bar_position(session_id)
    session_size = session_id.groupby(session_id).transform("size")
    is_last_bar_of_session = bar_pos == (session_size - 1)

    atr_at_session_end = atr_raw.where(is_last_bar_of_session)
    atr_pre_session = atr_at_session_end.ffill().shift(1)

    # Apertura de la primera barra de cada sesión, propagada a toda la sesión
    first_open = df["open"].groupby(session_id).transform("first")

    # Desplazamiento acumulado del día hasta la barra actual (close actual - open sesión)
    day_move = df["close"] - first_open

    # Posición (desde el final) de cada barra dentro de su sesión
    bars_from_close = session_size - 1 - bar_pos

    out = pd.DataFrame(index=df.index)
    out["atr_pre_session"] = atr_pre_session
    out["day_move"] = day_move
    out["day_move_in_atr"] = day_move / atr_pre_session
    out["bars_from_close"] = bars_from_close
    out["is_last_bar_of_session"] = is_last_bar_of_session.astype(float)
    out["entry_bar_from_close"] = float(entry_bar_from_close)
    out["move_threshold_atr"] = float(move_threshold_atr)
    return out


def generate_signals(df, move_threshold_atr, entry_bar_from_close, atr_len):
    ind = indicators(df, move_threshold_atr, entry_bar_from_close, atr_len)

    valid_atr = ind["atr_pre_session"].notna() & (ind["atr_pre_session"] > 0)

    is_entry_bar = ind["bars_from_close"] == entry_bar_from_close
    big_move = ind["day_move"] > (move_threshold_atr * ind["atr_pre_session"])

    entries = (is_entry_bar & big_move & valid_atr).fillna(False)
    exits = (ind["is_last_bar_of_session"] > 0.5).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits