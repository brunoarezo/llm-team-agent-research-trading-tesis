import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (11, 21, "int"),
    "hora_apertura": (5, 15, "int"),
    "barras_min": (2, 9, "int"),
}


def _session_pieces(df, hora_apertura, hora_cierre):
    horas = pd.Series(df.index.hour, index=df.index)
    fecha = pd.Series(df.index.date, index=df.index)

    es_barra_sesion = (
        (horas >= hora_apertura)
        & (horas <= hora_cierre)
        & (df["volume"] > 0)
    )

    # Conteo acumulado de barras de sesion dentro del dia, usando solo
    # la barra actual y las anteriores del mismo dia (sin mirar al futuro).
    conteo_acumulado = es_barra_sesion.astype(float).groupby(fecha).cumsum()

    return horas, es_barra_sesion, conteo_acumulado


def indicators(df, hora_cierre, hora_apertura, barras_min):
    horas, es_barra_sesion, conteo_acumulado = _session_pieces(
        df, hora_apertura, hora_cierre
    )

    out = pd.DataFrame(index=df.index)
    out["hora"] = horas.astype(float)
    out["es_barra_sesion"] = es_barra_sesion.astype(float)
    out["barras_sesion_acumuladas"] = conteo_acumulado
    out["barras_min_umbral"] = float(barras_min)
    return out


def generate_signals(df, hora_cierre, hora_apertura, barras_min):
    horas, es_barra_sesion, conteo_acumulado = _session_pieces(
        df, hora_apertura, hora_cierre
    )

    # Entrada: barra que cierra a hora_cierre, que ademas es una barra de
    # sesion valida, y solo si ese dia acumulo al menos barras_min barras
    # de contado con volumen no nulo (el conteo acumulado en la ultima
    # barra de la ventana de sesion equivale al total del dia).
    entradas = (
        (horas == hora_cierre)
        & es_barra_sesion
        & (conteo_acumulado >= barras_min)
    )

    # Salida: primera barra de sesion del dia (normalmente la que cierra
    # a hora_apertura; si esa hora exacta no existe o tiene volumen nulo,
    # cae de forma natural en la primera barra disponible tras la
    # reapertura, porque es la primera con conteo acumulado == 1).
    salidas = es_barra_sesion & (conteo_acumulado == 1.0)

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas