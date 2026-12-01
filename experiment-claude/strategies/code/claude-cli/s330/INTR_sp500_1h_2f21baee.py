import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (6, 20, "int"),
    "crash_pct": (0.003, 0.05, "float"),
    "hold_bars": (1, 12, "int"),
}


def _session_open(df):
    # Fecha de sesión por barra (índice ya está ordenado cronológicamente).
    session_date = pd.Series(df.index.date, index=df.index)
    # True en la primera barra observada de cada sesión (causal: solo mira
    # hacia atrás, compara con la barra anterior).
    is_first_bar = session_date.ne(session_date.shift(1))
    # El open de la primera barra de la sesión, propagado hacia adelante
    # solo con ffill (nunca con bfill): en cada barra usa exclusivamente
    # opens ya conocidos hasta ese momento.
    session_open = df["open"].where(is_first_bar).ffill()
    return session_open


def indicators(df, entry_hour, crash_pct, hold_bars):
    session_open = _session_open(df)
    # Retorno de la sesión en curso hasta la barra actual (close actual vs
    # open de la primera barra de la sesión, ambos ya conocidos al cierre
    # de la barra actual).
    intraday_ret = df["close"] / session_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["intraday_ret"] = intraday_ret
    out["is_entry_hour"] = (df.index.hour == entry_hour).astype(int)
    return out


def generate_signals(df, entry_hour, crash_pct, hold_bars):
    ind = indicators(df, entry_hour, crash_pct, hold_bars)
    intraday_ret = ind["intraday_ret"]

    is_entry_hour = df.index.hour == entry_hour
    is_red_not_crash = (intraday_ret < 0) & (intraday_ret > -crash_pct)

    entries = (is_entry_hour & is_red_not_crash).fillna(False)

    # Salida hold_bars barras después de la entrada: desplazamiento hacia
    # adelante en el tiempo (shift positivo), no hacia atrás, por lo que
    # no introduce información futura.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits