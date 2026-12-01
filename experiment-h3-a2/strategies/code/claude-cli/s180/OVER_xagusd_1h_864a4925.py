import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (10, 16, "int"),
    "hora_cierre": (19, 23, "int"),
    "hora_reapertura": (4, 9, "int"),
    "umbral_ret": (0.001, 0.02, "float"),
    "rango_max": (1.0, 4.0, "float"),
}


def indicators(df, hora_apertura, hora_cierre, hora_reapertura, umbral_ret, rango_max):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()
    day_s = pd.Series(day, index=idx)

    is_open_bar = (hour == hora_apertura)
    is_close_bar = (hour == hora_cierre)

    if hora_apertura <= hora_cierre:
        in_session = (hour >= hora_apertura) & (hour <= hora_cierre)
    else:
        # sesión que cruzaría medianoche: fuera del alcance de esta tesis, se anula
        in_session = np.zeros(len(idx), dtype=bool)

    # precio de apertura de la sesión americana, propagado hacia adelante SOLO
    # dentro del mismo día (sin fuga entre sesiones)
    open_marked = pd.Series(np.where(is_open_bar, df["open"].values, np.nan), index=idx)
    session_open = open_marked.groupby(day_s).ffill()

    ret_sesion = df["close"] / session_open - 1.0

    # rango recorrido dentro de la sesión, acumulado bar a bar (running max/min),
    # reseteado cada día por el groupby -> en la barra de cierre coincide con el
    # rango total de la sesión ya cerrada
    high_masked = pd.Series(np.where(in_session, df["high"].values, np.nan), index=idx)
    low_masked = pd.Series(np.where(in_session, df["low"].values, np.nan), index=idx)
    sesion_high = high_masked.groupby(day_s).cummax()
    sesion_low = low_masked.groupby(day_s).cummin()
    rango_sesion = sesion_high - sesion_low

    # mediana de 20 sesiones previas del rango diario, evaluada SOLO en barras de
    # cierre y desplazada una sesión para excluir la sesión actual (sin fuga futura)
    rango_diario = rango_sesion.where(is_close_bar).dropna()
    mediana_rango_20 = rango_diario.rolling(20, min_periods=10).median().shift(1)
    mediana_rango_20 = mediana_rango_20.reindex(idx).ffill()

    ratio_rango = rango_sesion / mediana_rango_20

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["session_open"] = session_open
    out["ret_sesion"] = ret_sesion
    out["rango_sesion"] = rango_sesion
    out["mediana_rango_20"] = mediana_rango_20
    out["ratio_rango"] = ratio_rango
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, hora_apertura, hora_cierre, hora_reapertura, umbral_ret, rango_max):
    ind = indicators(df, hora_apertura, hora_cierre, hora_reapertura, umbral_ret, rango_max)

    condicion_direccion = ind["ret_sesion"] < -umbral_ret
    condicion_rango = ind["ratio_rango"] <= rango_max

    entries = ind["is_close_bar"] & condicion_direccion & condicion_rango
    entries = entries.fillna(False).reindex(df.index, fill_value=False)

    exits = (ind["hour"] == hora_reapertura)
    exits = exits.fillna(False).reindex(df.index, fill_value=False)

    return entries, exits