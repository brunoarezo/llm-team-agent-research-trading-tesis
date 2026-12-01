import pandas as pd
import numpy as np
import math

# Se asume que el índice del DataFrame está en hora de mercado (US/Eastern),
# convención habitual para instrumentos ligados al cash S&P 500 en este marco.

PARAM_SPACE = {
    "bars_before_close": (1, 4, "int"),      # nº de barras de 30 min contadas desde el cierre (1 = barra 15:30-16:00)
    "max_down_session_pct": (0.5, 5.0, "float"),  # x: no entrar si el retorno de sesión < -x%
    "bars_after_open": (1, 4, "int"),        # nº de barras de 30 min tras la reapertura en la que se sale (1 = barra 09:30-10:00)
}


def _session_masks(df):
    """Devuelve (is_regular, session_open causal) sin usar información futura."""
    idx = df.index
    t = idx.time

    regular_open_t = pd.Timestamp("09:30").time()
    regular_close_t = pd.Timestamp("16:00").time()

    is_regular = (t >= regular_open_t) & (t < regular_close_t)
    is_regular = pd.Series(is_regular, index=idx)

    day = pd.Series(idx.normalize(), index=idx)

    # Precio de apertura, visible solo en barras de sesión regular; NaN en el resto.
    open_masked = df["open"].where(is_regular)

    # ffill es estrictamente causal: solo propaga valores pasados/actuales hacia
    # delante dentro del mismo día. Antes de la primera barra regular del día
    # queda en NaN (correctamente desconocido), nunca se usa un valor futuro.
    session_open = open_masked.groupby(day).ffill()

    return is_regular, session_open, day


def indicators(df, bars_before_close, max_down_session_pct, bars_after_open):
    is_regular, session_open, day = _session_masks(df)

    # Retorno acumulado de la sesión regular hasta la barra actual (causal:
    # usa el open de la primera barra regular del día -ya ocurrida- y el
    # close de la barra presente, nunca cierres futuros ni el cierre final del día).
    session_return_pct = (df["close"] - session_open) / session_open * 100.0

    idx = df.index
    entry_time = (pd.Timestamp("16:00") - pd.Timedelta(minutes=30 * bars_before_close)).time()
    exit_time = (pd.Timestamp("09:30") + pd.Timedelta(minutes=30 * (bars_after_open - 1))).time()

    is_entry_bar = (idx.time == entry_time).astype(float)
    is_exit_bar = (idx.time == exit_time).astype(float)

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["session_return_pct"] = session_return_pct
    out["is_entry_bar"] = is_entry_bar
    out["is_exit_bar"] = is_exit_bar
    return out


def generate_signals(df, bars_before_close, max_down_session_pct, bars_after_open):
    ind = indicators(df, bars_before_close, max_down_session_pct, bars_after_open)

    entries = (ind["is_entry_bar"] > 0) & (ind["session_return_pct"] >= -max_down_session_pct)
    exits = ind["is_exit_bar"] > 0

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits