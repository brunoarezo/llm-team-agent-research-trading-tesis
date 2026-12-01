import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 18, "int"),
    "banda_ret": (0.15, 0.85, "float"),
    "n_mediana": (5, 40, "int"),
    "mult_mediana": (0.7, 1.3, "float"),
}


def _session_id(index, hora_cierre):
    # Cada sesión europea termina en la barra de 2h cuya hora de cierre
    # coincide con `hora_cierre`. Definimos el id de sesión como la fecha
    # de esa barra de cierre: todas las barras del mismo "día de sesión"
    # (incluida la barra de cierre) comparten id; una barra que cae
    # después del cierre pertenece a la sesión del día siguiente.
    hours = index.hour
    dates = index.normalize()
    session_date = dates.where(hours <= hora_cierre, dates + pd.Timedelta(days=1))
    return session_date


def indicators(df, hora_cierre, banda_ret, n_mediana, mult_mediana):
    idx = df.index
    sess_id = _session_id(idx, hora_cierre)

    sess = pd.DataFrame(
        {
            "open": df["open"].values,
            "high": df["high"].values,
            "low": df["low"].values,
            "close": df["close"].values,
            "hour": idx.hour,
            "sess_id": sess_id,
        },
        index=idx,
    )

    # Open de la sesión: primer open de cada grupo, propagado hacia
    # adelante dentro del grupo (solo usa barras pasadas de la sesión).
    grp = sess.groupby("sess_id")
    sess_open = grp["open"].transform("first")

    # Máximo y mínimo acumulados DENTRO de la sesión hasta la barra actual
    # (running max/min, sin mirar al futuro).
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()

    ret_sesion = sess["close"] / sess_open - 1.0
    rango_sesion = (running_high - running_low) / sess_open

    # Marca si la barra actual es la barra de cierre de la sesión europea
    # (la que cae en la hora `hora_cierre`).
    es_cierre_sesion = (sess["hour"] == hora_cierre)

    # Marca si la barra actual es la primera barra de la sesión (apertura).
    es_apertura_sesion = sess_id != sess_id.shift(1)
    es_apertura_sesion.iloc[0] = True

    # Mediana móvil del rango de sesión, calculada SOLO sobre valores de
    # sesiones ya cerradas (evaluada en la barra de cierre de cada sesión,
    # luego desplazada una sesión hacia adelante para no usar la sesión
    # actual). Trabajamos a nivel de barra: rango_sesion_cierre solo tiene
    # valor no-nulo en las barras de cierre; ffill propaga el último valor
    # de sesión cerrada conocido.
    rango_en_cierre = rango_sesion.where(es_cierre_sesion)
    rango_en_cierre_ffill = rango_en_cierre.ffill()
    # mediana móvil sobre la serie de rangos de sesiones cerradas (una
    # observación por sesión, tomada solo en las barras de cierre)
    rango_cierres_serie = rango_en_cierre.dropna()
    mediana_cierres = rango_cierres_serie.rolling(n_mediana, min_periods=n_mediana).median()
    # Reindexar a las barras originales (solo definido en barras de cierre)
    # y luego forward-fill para que esté disponible en la barra de cierre
    # siguiente (usa mediana de sesiones estrictamente anteriores porque
    # el rolling en `rango_cierres_serie` en la posición t usa hasta t,
    # y esa t es la sesión que se está evaluando ahora mismo -> por eso
    # excluimos la sesión actual desplazando un paso en el índice de
    # sesiones cerradas).
    mediana_shift = mediana_cierres.shift(1)
    mediana_por_barra = mediana_shift.reindex(sess.index)
    mediana_por_barra = mediana_por_barra.ffill()

    out = pd.DataFrame(
        {
            "ret_sesion": ret_sesion.values,
            "rango_sesion": rango_sesion.values,
            "es_cierre_sesion": es_cierre_sesion.values,
            "es_apertura_sesion": es_apertura_sesion.values,
            "mediana_rango": mediana_por_barra.values,
            "umbral_ret": (banda_ret * rango_sesion).values,
            "umbral_mediana": (mult_mediana * mediana_por_barra).values,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_cierre, banda_ret, n_mediana, mult_mediana):
    ind = indicators(df, hora_cierre, banda_ret, n_mediana, mult_mediana)

    es_cierre = ind["es_cierre_sesion"]
    es_apertura = ind["es_apertura_sesion"]

    cond_direccional = ind["ret_sesion"].abs() < ind["umbral_ret"]
    cond_tranquila = ind["rango_sesion"] < ind["umbral_mediana"]
    tiene_mediana = ind["mediana_rango"].notna()

    entries = es_cierre & cond_direccional & cond_tranquila & tiene_mediana
    entries = entries.fillna(False)

    exits = es_apertura & (~es_cierre)
    exits = exits.fillna(False)

    return entries, exits