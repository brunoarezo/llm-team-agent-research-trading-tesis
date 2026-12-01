import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 17, "int"),
    "n_sesiones": (5, 40, "int"),
    "factor_actividad": (0.8, 2.5, "float"),
}


def _session_date(df):
    # Fecha de sesión (día calendario) para agrupar barras de una misma sesión.
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, hora_cierre, n_sesiones, factor_actividad):
    session_date = _session_date(df)

    # Primer open de cada sesión (conocido desde la primera barra de la sesión).
    session_open = df.groupby(session_date)["open"].transform("first")

    # Retorno acumulado de la sesión en curso, barra a barra (causal).
    session_return = df["close"] / session_open - 1.0

    # Volumen acumulado dentro de la sesión en curso (causal, cumsum intra-grupo).
    session_volume_cum = df.groupby(session_date)["volume"].cumsum()

    # Marca de "última barra de la sesión de contado" según el parámetro de hora.
    is_close_bar = pd.Series(
        (df.index.hour == hora_cierre).astype(float), index=df.index
    )

    # Volumen TOTAL de cada sesión ya cerrada (una fila por sesión).
    session_total_volume = df.groupby(session_date)["volume"].sum().sort_index()

    # Mediana de las n_sesiones sesiones PREVIAS (shift(1) excluye la sesión actual,
    # por lo que solo usa sesiones ya completadas: sin fuga de información futura).
    prev_median_by_session = (
        session_total_volume.shift(1)
        .rolling(n_sesiones, min_periods=n_sesiones)
        .median()
    )

    median_prev_volume = session_date.map(prev_median_by_session)
    volume_ratio = session_volume_cum / median_prev_volume

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["session_volume_cum"] = session_volume_cum
    out["median_prev_volume"] = median_prev_volume
    out["volume_ratio"] = volume_ratio
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, hora_cierre, n_sesiones, factor_actividad):
    ind = indicators(df, hora_cierre, n_sesiones, factor_actividad)

    es_barra_cierre = ind["is_close_bar"] > 0.5
    caida_intradia = ind["session_return"] < 0.0
    actividad_expandida = ind["volume_ratio"] > factor_actividad
    datos_suficientes = ind["median_prev_volume"].notna()

    entries = (
        es_barra_cierre
        & caida_intradia
        & actividad_expandida
        & datos_suficientes
    ).fillna(False)

    # Salida sin excepción una barra después de la entrada: al ser la entrada
    # exclusivamente la última barra de la sesión de contado, la barra
    # siguiente es, por construcción de los datos de sesión, la primera barra
    # (reapertura) de la sesión de contado siguiente. No hay stop intranoche:
    # el riesgo overnight es la fuente de la prima.
    exits = entries.shift(1).fillna(False)

    return entries.astype(bool), exits.astype(bool)