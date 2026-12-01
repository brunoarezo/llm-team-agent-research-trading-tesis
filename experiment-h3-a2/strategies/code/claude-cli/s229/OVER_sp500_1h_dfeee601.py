import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Filtro de actividad de tics sobre la prima overnight ya validada del sp500
#
# Cada barra horaria que cierra la sesión de contado (hora == hora_cierre) se
# usa para medir, con datos YA CERRADOS de esa sesión, cuánta actividad
# (volumen) tuvo el día y cómo terminó (retorno). Si la sesión fue tranquila
# (poco volumen respecto a su historia reciente) y no cerró en caída fuerte,
# se abre largo en esa misma barra de cierre y se liquida en la primera barra
# de la reapertura siguiente (hold fijo de una barra, sin parámetro de hold).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "dias_ma": (5, 60, "int"),        # nº de sesiones pasadas para la media de actividad
    "act_frac": (0.3, 1.2, "float"),  # umbral: actividad_sesion < act_frac * media
    "caida_max": (0.0, 0.05, "float"),# máxima caída tolerada en la sesión cerrada
    "hora_cierre": (12, 22, "int"),   # hora (en el índice del df) que marca el cierre de sesión
}


def _session_pieces(df, hora_cierre):
    """Construye, sin usar información futura, las series causales base."""
    idx = df.index
    # clave de sesión: fecha calendario de cada barra (derivada solo de su propio timestamp)
    date_key = idx.normalize()

    vol = df["volume"]
    op = df["open"]
    close = df["close"]

    # volumen acumulado DENTRO del día, en orden temporal -> causal (no mira el futuro)
    session_vol_cum = vol.groupby(date_key).cumsum()

    # primer open del día ya conocido desde la primera barra de la sesión -> causal
    first_open = op.groupby(date_key).transform("first")
    session_ret_cum = close / first_open - 1.0

    # barra que cierra la sesión (según el parámetro hora_cierre)
    is_close_bar = pd.Series(idx.hour == hora_cierre, index=idx)

    return session_vol_cum, session_ret_cum, is_close_bar


def indicators(df, dias_ma, act_frac, caida_max, hora_cierre):
    session_vol_cum, session_ret_cum, is_close_bar = _session_pieces(df, hora_cierre)

    # valores de la sesión, válidos solo en la barra de cierre; el resto NaN
    activity_at_close = session_vol_cum.where(is_close_bar)
    return_at_close = session_ret_cum.where(is_close_bar)

    # media móvil de las últimas dias_ma sesiones CERRADAS, excluyendo la actual,
    # calculada solo sobre las barras de cierre (una por sesión) y luego propagada
    # hacia adelante (ffill = solo usa información ya conocida, nunca futura)
    activity_only = activity_at_close.dropna()
    media_activity_sessions = (
        activity_only.rolling(dias_ma, min_periods=dias_ma).mean().shift(1)
    )
    media_activity = media_activity_sessions.reindex(df.index).ffill()

    # actividad y retorno de la última sesión completada, vigentes hasta el
    # siguiente cierre de sesión (propagación causal con ffill)
    actividad_sesion = activity_at_close.ffill()
    retorno_sesion = return_at_close.ffill()

    out = pd.DataFrame(index=df.index)
    out["actividad_sesion"] = actividad_sesion
    out["media_actividad"] = media_activity
    out["retorno_sesion"] = retorno_sesion
    out["is_session_close"] = is_close_bar.astype(float)
    return out


def generate_signals(df, dias_ma, act_frac, caida_max, hora_cierre):
    ind = indicators(df, dias_ma, act_frac, caida_max, hora_cierre)
    idx = df.index
    is_close_bar = pd.Series(idx.hour == hora_cierre, index=idx)

    cond_valid = (
        ind["media_actividad"].notna()
        & ind["actividad_sesion"].notna()
        & ind["retorno_sesion"].notna()
    )
    cond_activity = ind["actividad_sesion"] < (act_frac * ind["media_actividad"])
    cond_drawdown = ind["retorno_sesion"] > -caida_max

    entries = (is_close_bar & cond_valid & cond_activity & cond_drawdown).fillna(False)
    entries = entries.astype(bool)

    # salida en la primera barra tras el cierre (la reapertura), sin hold variable
    exits = is_close_bar.shift(1).fillna(False).astype(bool)

    return entries, exits