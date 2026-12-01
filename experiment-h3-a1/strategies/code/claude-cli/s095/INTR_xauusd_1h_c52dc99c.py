import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 4, "int"),
    "hold_bars": (2, 10, "int"),
    "ret_min": (0.005, 0.05, "float"),
    "session_bars": (4, 14, "int"),
}


def indicators(df, entry_hour, hold_bars, ret_min, session_bars):
    hour = df.index.hour
    dayofweek = df.index.dayofweek

    # Retorno de la sesión americana previa, calculado solo con cierres
    # estrictamente pasados (shift(1) y shift(1+session_bars)): no usa
    # ninguna información de la barra actual ni futura.
    close_lag1 = df["close"].shift(1)
    close_lag_session = df["close"].shift(1 + session_bars)
    prev_session_ret = close_lag1 / close_lag_session - 1.0

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["dayofweek"] = dayofweek
    out["prev_session_ret"] = prev_session_ret
    return out


def generate_signals(df, entry_hour, hold_bars, ret_min, session_bars):
    ind = indicators(df, entry_hour, hold_bars, ret_min, session_bars)

    is_entry_day = ind["dayofweek"].isin([1, 2, 3])  # martes, miércoles, jueves
    is_entry_hour = ind["hour"] == entry_hour
    not_crashing = ind["prev_session_ret"] > -ret_min

    entries = (is_entry_day & is_entry_hour & not_crashing).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo fijo: hold_bars barras después de cada entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits