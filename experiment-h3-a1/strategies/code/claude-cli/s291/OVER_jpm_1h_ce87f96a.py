import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_max": (0.5, 3.0, "float"),
    "n_rango": (10, 60, "int"),
    "salida_barra": (1, 4, "int"),
    "barras_sesion": (5, 9, "int"),
}


def _session_id(df, barras_sesion):
    # Numera las sesiones regulares asumiendo barras_sesion barras por
    # sesion, en el orden en que aparecen en el df (ya ordenado por fecha).
    n = len(df)
    return pd.Series(np.arange(n) // barras_sesion, index=df.index)


def indicators(df, rango_max, n_rango, salida_barra, barras_sesion):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session_id = _session_id(df, barras_sesion)

    # Maximo y minimo acumulado dentro de cada sesion (solo con barras
    # ya cerradas hasta el momento, sin mirar el futuro de la sesion).
    grp = session_id
    session_high = high.groupby(grp).cummax()
    session_low = low.groupby(grp).cummin()

    # Posicion de la barra dentro de la sesion (0-indexada).
    bar_in_session = pd.Series(np.arange(len(df)), index=df.index) - grp * barras_sesion

    # Rango de la sesion en curso hasta la barra actual, normalizado por el cierre.
    session_range_ratio = (session_high - session_low) / close

    # Es la ultima barra de la sesion (cierre de sesion regular).
    is_last_bar = bar_in_session == (barras_sesion - 1)

    # Serie de ratios de rango solo en los cierres de sesion (resto NaN),
    # para poder construir la mediana movil sobre sesiones ya cerradas.
    closed_session_ratio = session_range_ratio.where(is_last_bar)
    closed_session_ratio_ffill = closed_session_ratio.ffill()

    # Mediana movil de las ultimas n_rango sesiones cerradas (usando solo
    # valores registrados en cierres de sesion, shift(1) para excluir la
    # sesion que acaba de cerrar de su propia referencia historica).
    ratio_solo_cierres = closed_session_ratio.dropna()
    mediana_por_cierre = ratio_solo_cierres.rolling(n_rango, min_periods=n_rango).median()
    mediana_prev = mediana_por_cierre.shift(1)
    # Reindexar/propagar al df completo para tener un valor continuo por barra.
    mediana_rango_hist = mediana_prev.reindex(df.index).ffill()

    umbral_rango = mediana_rango_hist * rango_max

    out = pd.DataFrame(index=df.index)
    out["session_range_ratio"] = session_range_ratio
    out["mediana_rango_hist"] = mediana_rango_hist
    out["umbral_rango"] = umbral_rango
    out["is_last_bar"] = is_last_bar.astype(float)
    out["bar_in_session"] = bar_in_session
    return out


def generate_signals(df, rango_max, n_rango, salida_barra, barras_sesion):
    ind = indicators(df, rango_max, n_rango, salida_barra, barras_sesion)

    is_last_bar = ind["is_last_bar"] == 1.0
    rango_ok = ind["session_range_ratio"] < ind["umbral_rango"]
    umbral_valido = ind["umbral_rango"].notna()

    entries = is_last_bar & rango_ok & umbral_valido
    entries = entries.fillna(False)

    # Salida: barra numero salida_barra (1-indexada) de la sesion siguiente
    # a cada entrada, es decir, salida_barra-1 en indice 0-based dentro de
    # esa sesion. Como las entradas ocurren en la ultima barra de una
    # sesion (posicion barras_sesion-1), la salida cae salida_barra barras
    # despues en el array de barras (si salida_barra <= barras_sesion).
    exits = entries.shift(salida_barra).fillna(False).astype(bool)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits