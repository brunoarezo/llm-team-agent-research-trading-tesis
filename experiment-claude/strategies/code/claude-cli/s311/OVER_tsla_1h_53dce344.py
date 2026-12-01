import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "q": (0.1, 0.5, "float"),
    "vol_ratio": (0.8, 2.5, "float"),
    "vol_lookback": (10, 40, "int"),
}


def _session_id(idx):
    return pd.Series(idx.date, index=idx)


def indicators(df, n_rango, q, vol_ratio, vol_lookback):
    sess = _session_id(df.index)

    # posición dentro de la sesión (0-based) usando solo barras cerradas
    bar_in_session = sess.groupby(sess).cumcount()

    # rango móvil (min/max) de las últimas n_rango barras cerradas
    roll_min = df["close"].rolling(n_rango, min_periods=n_rango).min()
    roll_max = df["close"].rolling(n_rango, min_periods=n_rango).max()
    rng = roll_max - roll_min
    umbral_precio = roll_min + q * rng

    close_in_low_quartile = (df["close"] <= umbral_precio) & rng.notna()

    # volumen acumulado dentro de la sesión hasta la barra actual (incluida)
    vol_acum_sesion = df.groupby(sess)["volume"].cumsum()

    # último valor de volumen acumulado de cada sesión completada (para mediana histórica)
    ultimo_acum_por_sesion = vol_acum_sesion.groupby(sess).transform("last")
    # serie de un valor por sesión (el total final de esa sesión), alineado a la última barra
    total_por_sesion = df.groupby(sess)["volume"].transform("sum")

    # mediana de vol_lookback sesiones anteriores (excluyendo la sesión actual)
    sesiones_unicas = sess.drop_duplicates()
    totales_por_sesion_unica = df.groupby(sess)["volume"].sum()
    mediana_totales = totales_por_sesion_unica.rolling(
        vol_lookback, min_periods=vol_lookback
    ).median().shift(1)  # shift(1): excluye la sesión actual, solo sesiones ya cerradas

    mediana_por_barra = sess.map(mediana_totales)

    vol_ratio_actual = vol_acum_sesion / mediana_por_barra

    out = pd.DataFrame(index=df.index)
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["umbral_precio"] = umbral_precio
    out["close_in_low_quartile"] = close_in_low_quartile.astype(float)
    out["vol_acum_sesion"] = vol_acum_sesion
    out["mediana_vol_sesiones"] = mediana_por_barra
    out["vol_ratio_actual"] = vol_ratio_actual
    out["bar_in_session"] = bar_in_session
    return out


def generate_signals(df, n_rango, q, vol_ratio, vol_lookback):
    ind = indicators(df, n_rango, q, vol_ratio, vol_lookback)
    sess = _session_id(df.index)

    n_barras_sesion = sess.groupby(sess).transform("size")
    bar_in_session = ind["bar_in_session"]

    es_ultima_barra_sesion = (bar_in_session == (n_barras_sesion - 1))
    es_primera_barra_sesion = (bar_in_session == 0)

    # condiciones evaluadas sobre la penúltima barra cerrada de la sesión,
    # es decir, la barra anterior a la barra de entrada (shift(1), pasado)
    cond_precio = ind["close_in_low_quartile"].shift(1).fillna(False).astype(bool)
    cond_volumen = (ind["vol_ratio_actual"].shift(1) > vol_ratio).fillna(False)

    entries = es_ultima_barra_sesion & cond_precio & cond_volumen

    # asegurarse de que la barra anterior pertenezca a la misma sesión
    misma_sesion_anterior = (sess == sess.shift(1))
    entries = entries & misma_sesion_anterior

    exits = es_primera_barra_sesion.copy()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits