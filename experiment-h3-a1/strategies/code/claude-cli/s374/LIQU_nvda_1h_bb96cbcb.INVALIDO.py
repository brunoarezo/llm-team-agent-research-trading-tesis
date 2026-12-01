import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.1, 0.5, "float"),
    "ret_thresh": (0.1, 2.0, "float"),
    "atr_window": (5, 30, "int"),
}


def _session_date(df):
    return df.index.normalize()


def _last_bar_of_session_mask(df):
    dates = _session_date(df)
    next_date = np.roll(dates.values, -1)
    is_last = dates.values != next_date
    is_last[-1] = True
    return pd.Series(is_last, index=df.index)


def _atr(df, atr_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, close_pos, ret_thresh, atr_window):
    dates = _session_date(df)
    out = pd.DataFrame(index=df.index)

    # Posición del cierre dentro del rango de la propia barra
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    bar_close_position = (df["close"] - df["low"]) / rng
    out["bar_close_position"] = bar_close_position

    # Open de la primera barra de cada sesión, propagado hacia adelante
    session_open = df.groupby(dates)["open"].transform("first")
    out["session_open"] = session_open

    # Retorno de sesión hasta la barra actual (usando solo datos ya cerrados)
    session_return = (df["close"] - session_open) / session_open
    out["session_return"] = session_return

    # ATR para normalizar el umbral de retorno
    atr = _atr(df, atr_window)
    out["atr"] = atr
    atr_pct = atr / df["close"].shift(1)
    out["atr_pct"] = atr_pct

    out["session_return_in_atr"] = session_return / atr_pct

    out["is_last_bar_of_session"] = _last_bar_of_session_mask(df)
    out["is_first_bar_of_session"] = dates.values != np.roll(dates.values, 1)

    return out


def generate_signals(df, close_pos, ret_thresh, atr_window):
    ind = indicators(df, close_pos, ret_thresh, atr_window)

    is_last = ind["is_last_bar_of_session"].fillna(False)
    is_first = ind["is_first_bar_of_session"].fillna(False)

    bar_closed_low = ind["bar_close_position"] < close_pos
    session_weak = ind["session_return_in_atr"] < -ret_thresh

    valid = ind["atr_pct"].notna() & ind["bar_close_position"].notna()

    entries_raw = is_last & bar_closed_low & session_weak & valid
    entries_raw = entries_raw.fillna(False)

    # La salida ocurre en el cierre de la primera barra de la sesión siguiente:
    # se activa una barra después de cada entrada (la próxima barra en el
    # índice, que por construcción de is_last_bar_of_session es la primera
    # barra de la sesión siguiente).
    exits_raw = entries_raw.shift(1).fillna(False) & is_first

    entries = entries_raw.reindex(df.index, fill_value=False).astype(bool)
    exits = exits_raw.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits