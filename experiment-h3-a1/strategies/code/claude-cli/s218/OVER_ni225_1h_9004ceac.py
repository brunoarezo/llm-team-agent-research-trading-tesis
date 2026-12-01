import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 8.0, "float"),
}


def _estructura_horaria(df):
    """
    Identifica, a partir del CALENDARIO del propio instrumento (no de sus
    precios), dos instantes fijos del dia:
      - close_tod: minuto del dia (0-1439) de la ULTIMA barra horaria antes
        del hueco horario mas largo (cierre de la sesion de contado
        japonesa).
      - reopen_tod: minuto del dia de la PRIMERA barra tras ese hueco
        (reapertura).
    Se calcula una unica vez sobre todo el indice temporal disponible:
    equivale a conocer el horario de negociacion de la bolsa (informacion
    publica y fija, conocida de antemano por cualquier participante), no
    una fuga de informacion sobre precios futuros. En ningun momento se
    usan open/high/low/close/volume para este calculo, solo timestamps.
    Una vez fijados close_tod / reopen_tod, las senales se evaluan barra a
    barra comparando la hora del reloj de esa barra (informacion 100%
    disponible en el momento), sin mirar hacia adelante.
    """
    idx = df.index
    minutos_dia = idx.hour * 60 + idx.minute

    ts = pd.Series(idx, index=idx)
    gap_horas = ts.diff().dt.total_seconds() / 3600.0  # gap con la barra ANTERIOR (causal)

    tmp = pd.DataFrame({"tod": minutos_dia, "gap": gap_horas.values})
    resumen = tmp.groupby("tod")["gap"].agg(["median", "count"])
    resumen = resumen[resumen["count"] >= 5]

    if resumen.empty:
        return None, None

    reopen_tod = int(resumen["median"].idxmax())
    reopen_mask = (minutos_dia == reopen_tod)

    posiciones = np.flatnonzero(reopen_mask)
    posiciones_prev = posiciones[posiciones > 0] - 1
    if len(posiciones_prev) == 0:
        return None, None
    tods_prev = minutos_dia[posiciones_prev]
    close_tod = int(pd.Series(tods_prev).mode().iloc[0])

    return close_tod, reopen_tod


def indicators(df, umbral_caida):
    idx = df.index
    minutos_dia = idx.hour * 60 + idx.minute

    ts = pd.Series(idx, index=idx)
    gap_horas = ts.diff().dt.total_seconds() / 3600.0

    close_tod, reopen_tod = _estructura_horaria(df)

    if close_tod is None:
        cero = pd.Series(0.0, index=df.index)
        return pd.DataFrame({
            "gap_horas": gap_horas,
            "es_barra_cierre": cero,
            "es_barra_reapertura": cero,
            "retorno_sesion": cero,
        })

    es_barra_cierre = pd.Series(minutos_dia == close_tod, index=df.index).astype(float)
    es_barra_reapertura = pd.Series(minutos_dia == reopen_tod, index=df.index).astype(float)

    session_id = es_barra_reapertura.astype(int).cumsum()
    primer_close_sesion = df.groupby(session_id)["close"].transform("first")
    retorno_sesion = df["close"] / primer_close_sesion - 1.0

    out = pd.DataFrame({
        "gap_horas": gap_horas,
        "es_barra_cierre": es_barra_cierre,
        "es_barra_reapertura": es_barra_reapertura,
        "retorno_sesion": retorno_sesion,
    }, index=df.index)
    return out


def generate_signals(df, umbral_caida):
    ind = indicators(df, umbral_caida)

    close_tod, reopen_tod = _estructura_horaria(df)

    if close_tod is None:
        vacio = pd.Series(False, index=df.index)
        return vacio, vacio

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    es_barra_reapertura = ind["es_barra_reapertura"] > 0.5

    session_id = es_barra_reapertura.astype(int).cumsum()
    sesion_valida = session_id > 0  # descarta la sesion inicial truncada al comienzo del historico

    umbral = -abs(umbral_caida) / 100.0
    no_colapso = ind["retorno_sesion"] >= umbral

    entradas = es_barra_cierre & sesion_valida & no_colapso
    salidas = es_barra_reapertura

    return entradas, salidas