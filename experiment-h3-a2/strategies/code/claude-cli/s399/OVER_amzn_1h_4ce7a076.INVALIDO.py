import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (0.001, 0.03, "float"),
    "ma_len": (10, 250, "int"),
    "hold_bars": (1, 3, "int"),
}


def _session_day_key(df):
    # Clave de día calendario para agrupar barras de una misma sesión regular.
    return df.index.normalize()


def _is_last_bar_of_session(df):
    day_key = _session_day_key(df)
    # Para cada día, la última barra observada (asumiendo índice ordenado
    # cronológicamente) es la que cierra la sesión regular.
    rank_from_end = df.groupby(day_key).cumcount(ascending=False)
    return rank_from_end == 0


def _session_open(df):
    day_key = _session_day_key(df)
    # Apertura de la sesión en curso, disponible desde la primera barra del día.
    return df.groupby(day_key)["open"].transform("first")


def indicators(df, ret_max, ma_len, hold_bars):
    close = df["close"]

    session_open = _session_open(df)
    ret_session = (close - session_open) / session_open

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    is_last_bar = _is_last_bar_of_session(df).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret_session"] = ret_session
    out["ma"] = ma
    out["is_last_bar"] = is_last_bar
    out["ret_max_level"] = float(ret_max)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, ret_max, ma_len, hold_bars):
    close = df["close"]

    session_open = _session_open(df)
    ret_session = (close - session_open) / session_open
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    is_last_bar = _is_last_bar_of_session(df)

    valid = ma.notna()

    cond_no_euforia = ret_session < ret_max
    cond_tendencia = close > ma

    entries = is_last_bar & cond_no_euforia & cond_tendencia & valid
    entries = entries.fillna(False)

    # Salida incondicional por tiempo: hold_bars barras después de la entrada,
    # sobre barras ya transcurridas (shift hacia adelante, sin usar futuro).
    exits = entries.shift(hold_bars, fill_value=False)
    exits = exits.astype(bool)

    entries = entries.astype(bool)

    return entries, exits