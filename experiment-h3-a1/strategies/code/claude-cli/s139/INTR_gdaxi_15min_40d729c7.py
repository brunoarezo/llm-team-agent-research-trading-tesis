import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),
    "hora_us_ini": (13, 17, "int"),
    "hora_us_fin": (19, 23, "int"),
    "umbral_us": (0.0, 0.02, "float"),
    "hold_bars": (2, 6, "int"),
}


def _cierre_en_hora(df, hora):
    """
    Para cada dia calendario presente en df, devuelve el 'close' de la unica
    barra de 15min cuya hora == hora y minuto == 0. Se indexa por la fecha
    (normalizada a medianoche) de esa barra. No usa informacion futura: solo
    lee el close de barras ya cerradas.
    """
    idx = df.index
    mask = (idx.hour == hora) & (idx.minute == 0)
    sub = df.loc[mask, "close"].copy()
    sub.index = sub.index.normalize()
    sub = sub[~sub.index.duplicated(keep="last")]
    return sub


def _bloques_base(df, hora_apertura, hora_us_ini, hora_us_fin):
    idx = df.index
    fecha = idx.normalize()

    # Retorno cierre-a-cierre de la sesion americana previa del propio gdaxi,
    # calculado con barras YA CERRADAS de un dia calendario concreto.
    cierre_us_ini = _cierre_en_hora(df, hora_us_ini)
    cierre_us_fin = _cierre_en_hora(df, hora_us_fin)
    r_us_por_dia = (cierre_us_fin / cierre_us_ini) - 1.0

    # Se asocia el retorno de la sesion americana del dia D al dia D+1 (que es
    # cuando abre la sesion europea siguiente). Sigue siendo pasado: para
    # cualquier barra del dia D+1 esa sesion americana ya termino.
    r_us_dia_siguiente = r_us_por_dia.copy()
    r_us_dia_siguiente.index = r_us_dia_siguiente.index + pd.Timedelta(days=1)
    mapa_r_us = r_us_dia_siguiente.to_dict()

    r_us = pd.Series(fecha, index=idx).map(mapa_r_us).astype(float)

    # Barra de apertura europea del propio dia (aun no confirma nada hasta
    # que dicha barra cierra).
    es_apertura = (idx.hour == hora_apertura) & (idx.minute == 0)
    es_apertura = pd.Series(es_apertura, index=idx)

    close_s = df["close"]
    open_s = df["open"]
    ret_apertura = pd.Series(np.nan, index=idx)
    ret_apertura[es_apertura] = (close_s[es_apertura] / open_s[es_apertura]) - 1.0

    return r_us, es_apertura, ret_apertura


def indicators(df, hora_apertura, hora_us_ini, hora_us_fin, umbral_us, hold_bars):
    r_us, es_apertura, ret_apertura = _bloques_base(
        df, hora_apertura, hora_us_ini, hora_us_fin
    )

    margen_us = r_us - umbral_us

    out = pd.DataFrame(index=df.index)
    out["r_us"] = r_us
    out["margen_us"] = margen_us
    out["es_apertura"] = es_apertura.astype(float)
    out["ret_apertura"] = ret_apertura
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_apertura, hora_us_ini, hora_us_fin, umbral_us, hold_bars):
    r_us, es_apertura, ret_apertura = _bloques_base(
        df, hora_apertura, hora_us_ini, hora_us_fin
    )

    # La barra siguiente a la de apertura es donde se puede entrar: usamos
    # shift(1), es decir, solo informacion de la barra anterior ya cerrada.
    prev_es_apertura = es_apertura.shift(1).fillna(False).astype(bool)
    prev_ret_apertura = ret_apertura.shift(1)
    confirmacion_flujo = prev_ret_apertura > 0

    entries = prev_es_apertura & confirmacion_flujo & (r_us > umbral_us)
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits