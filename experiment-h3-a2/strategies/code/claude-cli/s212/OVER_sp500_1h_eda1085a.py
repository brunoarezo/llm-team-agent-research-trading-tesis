import pandas as pd
import numpy as np

# Horas de sesión de contado asumidas para el índice americano de referencia
# (NYSE cash: 09:30-16:00 hora de mercado). Al trabajar en barras de 1h se
# aproxima con la hora de la marca de tiempo de cada barra: la barra que
# arranca a las 9 es la primera de la sesión reabierta y la que arranca a
# las 15 es la última barra completa antes del cierre. Son constantes de
# calendario (conocidas de antemano, no derivadas de precios futuros), no
# parámetros libres de la estrategia.
OPEN_HOUR = 9
CLOSE_HOUR = 16


def _session_context(df, vol_n):
    """Construye, de forma causal, el contexto de sesión necesario:
    high/low acumulados de la sesión en curso (solo con barras ya vistas),
    posición relativa del cierre dentro de ese rango, y el rango medio de
    las `vol_n` sesiones previas (estrictamente anteriores al día actual).
    """
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    in_session = (hour >= OPEN_HOUR) & (hour < CLOSE_HOUR)

    high_masked = df["high"].where(in_session)
    low_masked = df["low"].where(in_session)

    # Acumulado DENTRO de la sesión que está transcurriendo: en cada barra
    # solo usa barras de ese mismo dia con indice <= barra actual (causal).
    session_high_so_far = high_masked.groupby(date).cummax()
    session_low_so_far = low_masked.groupby(date).cummin()
    session_range_so_far = session_high_so_far - session_low_so_far

    close_position = (df["close"] - session_low_so_far) / session_range_so_far.replace(0, np.nan)

    # Rango completo por dia de sesion (solo horas de contado), a nivel diario.
    daily_high = high_masked.groupby(date).max()
    daily_low = low_masked.groupby(date).min()
    daily_range = daily_high - daily_low

    # Media movil de rango de sesion desplazada UNA sesion completa: el valor
    # asignado al dia D solo usa dias estrictamente anteriores a D (D-vol_n..D-1).
    avg_range_prior_daily = daily_range.rolling(int(vol_n)).mean().shift(1)

    # Se reexpande a la frecuencia intradia solo con informacion de dias previos.
    avg_range_prior = date.map(avg_range_prior_daily)

    is_last_session_bar = hour == (CLOSE_HOUR - 1)
    is_first_session_bar = hour == OPEN_HOUR

    return {
        "session_high_so_far": session_high_so_far,
        "session_low_so_far": session_low_so_far,
        "session_range_so_far": session_range_so_far,
        "close_position": close_position,
        "avg_range_prior": avg_range_prior,
        "is_last_session_bar": is_last_session_bar,
        "is_first_session_bar": is_first_session_bar,
    }


PARAM_SPACE = {
    "band_width": (0.05, 0.45, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "vol_n": (5, 60, "int"),
}


def indicators(df, band_width, rango_mult, vol_n):
    ctx = _session_context(df, vol_n)

    range_ratio = ctx["session_range_so_far"] / ctx["avg_range_prior"].replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_high_so_far"] = ctx["session_high_so_far"]
    out["session_low_so_far"] = ctx["session_low_so_far"]
    out["session_range_so_far"] = ctx["session_range_so_far"]
    out["close_position"] = ctx["close_position"]
    out["avg_range_prior"] = ctx["avg_range_prior"]
    out["range_ratio"] = range_ratio
    out["pos_min"] = 0.5 - band_width
    out["pos_max"] = 0.5 + band_width
    out["rango_mult"] = float(rango_mult)
    out["is_last_session_bar"] = ctx["is_last_session_bar"].astype(float)
    out["is_first_session_bar"] = ctx["is_first_session_bar"].astype(float)
    return out


def generate_signals(df, band_width, rango_mult, vol_n):
    ctx = _session_context(df, vol_n)

    pos_min = 0.5 - band_width
    pos_max = 0.5 + band_width

    close_position = ctx["close_position"]
    session_range_so_far = ctx["session_range_so_far"]
    avg_range_prior = ctx["avg_range_prior"]

    pos_ok = (close_position >= pos_min) & (close_position <= pos_max)
    range_ok = session_range_so_far <= (rango_mult * avg_range_prior)

    valid = close_position.notna() & session_range_so_far.notna() & avg_range_prior.notna()

    entries = ctx["is_last_session_bar"] & pos_ok & range_ok & valid
    exits = ctx["is_first_session_bar"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits