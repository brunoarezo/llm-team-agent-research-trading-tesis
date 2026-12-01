import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "r": (0.1, 1.5, "float"),           # % de caída acumulada intradía para disparar la entrada
    "atr_n": (20, 200, "int"),          # ventana del ATR
    "atr_p": (50.0, 95.0, "float"),     # percentil del ATR (sobre las últimas 500 barras) exigido como techo
    "session_end_hour": (13, 23, "int"),# hora (del índice) en que arranca la última barra horaria de la sesión
}


def _session_metrics(df, atr_n, session_end_hour):
    session_date = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(
        df.index.date, index=df.index
    )
    if not isinstance(session_date, pd.Series):
        session_date = pd.Series(session_date, index=df.index)

    # Precio de apertura de la sesión: el "first" de un groupby siempre corresponde
    # a la barra cronológicamente más temprana del día, nunca a una barra futura.
    session_open = df.groupby(session_date)["open"].transform("first")

    # Retorno acumulado desde la apertura de sesión hasta la barra PREVIA ya cerrada.
    cum_ret_prev = (df["close"].shift(1) - session_open) / session_open

    # ATR clásico, usando solo información hasta la barra previa cerrada.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    # Umbral de percentil calculado con ventana móvil (solo pasado), nunca con
    # estadísticos sobre la serie completa.
    atr_threshold = atr.rolling(window=500, min_periods=atr_n).quantile(atr_p_global[0] / 100.0)
    atr_threshold_prev = atr_threshold.shift(1)

    # La hora de la barra es un dato de reloj conocido de antemano, no una
    # agregación sobre el grupo de la sesión (que sí filtraría información futura).
    hour = pd.Series(df.index.hour, index=df.index)
    is_last_bar = hour == session_end_hour
    is_penult_bar = hour == (session_end_hour - 1)

    return cum_ret_prev, atr_prev, atr_threshold_prev, is_penult_bar, is_last_bar


# pequeño truco para pasar atr_p sin cambiar la firma de _session_metrics
atr_p_global = [80.0]


def indicators(df, r, atr_n, atr_p, session_end_hour):
    atr_p_global[0] = atr_p
    cum_ret_prev, atr_prev, atr_threshold_prev, is_penult_bar, is_last_bar = _session_metrics(
        df, atr_n, session_end_hour
    )

    out = pd.DataFrame(index=df.index)
    out["cum_ret_prev"] = cum_ret_prev
    out["atr_prev"] = atr_prev
    out["atr_threshold_prev"] = atr_threshold_prev
    out["is_penult_bar"] = is_penult_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, r, atr_n, atr_p, session_end_hour):
    atr_p_global[0] = atr_p
    cum_ret_prev, atr_prev, atr_threshold_prev, is_penult_bar, is_last_bar = _session_metrics(
        df, atr_n, session_end_hour
    )

    threshold = -(r / 100.0)

    entries = (
        is_penult_bar
        & (cum_ret_prev <= threshold)
        & (atr_prev <= atr_threshold_prev)
    ).fillna(False)

    exits = is_last_bar.fillna(False)

    return entries, exits