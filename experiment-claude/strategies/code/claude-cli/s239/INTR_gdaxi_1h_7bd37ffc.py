import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "hora_salida": (6, 12, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "mult_tics": (0.5, 3.0, "float"),
    "n_hist": (10, 60, "int"),
}

# Cap de seguridad no discrecional para la duracion maxima de la posicion
# (en barras de 1h). No es parametro libre: solo evita quedar atrapado si
# la hora_salida no vuelve a aparecer en los datos.
_HOLD_MAX_BARS = 24


def indicators(df, hora_cierre, hora_salida, umbral_z, mult_tics, n_hist):
    hour = pd.Series(df.index.hour, index=df.index)
    ret = df["close"].pct_change()

    min_p = max(5, n_hist // 3)

    # Desviacion tipica y mediana de volumen de ESA MISMA hora del dia,
    # usando solo sesiones pasadas (shift(1) antes del rolling => nunca
    # incluye la barra actual ni el futuro).
    ret_hour_std = ret.groupby(hour).transform(
        lambda s: s.shift(1).rolling(n_hist, min_periods=min_p).std()
    )
    vol_hour_median = df["volume"].groupby(hour).transform(
        lambda s: s.shift(1).rolling(n_hist, min_periods=min_p).median()
    )

    z_score = (-ret) / ret_hour_std
    z_score = z_score.replace([np.inf, -np.inf], np.nan)

    vol_ratio = df["volume"] / vol_hour_median
    vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)

    # Cierre diario (ultima barra observada de cada dia) y su media movil
    # de tendencia, ambos desplazados un dia: para cualquier barra del dia
    # D solo se usa informacion consolidada hasta el dia D-1 (previa
    # sesion COMPLETA), nunca el propio dia D en curso.
    day = df.index.normalize()
    daily_close = df.groupby(day)["close"].last()
    daily_close_prev = daily_close.shift(1)
    daily_ma_prev = daily_close.rolling(n_hist, min_periods=min_p).mean().shift(1)

    day_series = pd.Series(day, index=df.index)
    prev_session_close = day_series.map(daily_close_prev)
    prev_session_trend_ma = day_series.map(daily_ma_prev)

    is_close_hour = (hour == hora_cierre).astype(float)
    is_exit_hour = (hour == hora_salida).astype(float)

    out = pd.DataFrame(
        {
            "ret": ret,
            "hour": hour.astype(float),
            "ret_hour_std": ret_hour_std,
            "vol_hour_median": vol_hour_median,
            "z_score": z_score,
            "vol_ratio": vol_ratio,
            "prev_session_close": prev_session_close,
            "prev_session_trend_ma": prev_session_trend_ma,
            "is_close_hour": is_close_hour,
            "is_exit_hour": is_exit_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_salida, umbral_z, mult_tics, n_hist):
    ind = indicators(df, hora_cierre, hora_salida, umbral_z, mult_tics, n_hist)

    hour = ind["hour"]

    cond_close_hour = hour == hora_cierre
    cond_weak = (ind["ret"] < 0) & (ind["z_score"] > umbral_z)
    cond_volume = ind["vol_ratio"] > mult_tics
    cond_trend = ind["prev_session_close"] > ind["prev_session_trend_ma"]

    entries = (cond_close_hour & cond_weak & cond_volume & cond_trend).fillna(False)
    entries = entries.astype(bool)

    # Barras transcurridas desde la ultima entrada (0 en la propia barra
    # de entrada), calculado solo con cumsum/cumcount => causal, sin mirar
    # al futuro.
    entry_id = entries.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount()
    force_exit = (entry_id > 0) & (bars_since_entry >= _HOLD_MAX_BARS)

    exit_hour_signal = hour == hora_salida

    exits = (exit_hour_signal | force_exit).fillna(False)
    exits = exits.astype(bool)

    return entries, exits