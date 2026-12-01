import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.15, 0.60, "float"),
}

# Hora fija (hora local de cotizacion) de la barra horaria que contiene el
# cierre de la sesion de contado del DAX (XETRA: 09:00-17:30). Es una
# constante de calendario/estructura de mercado, no un parametro de ajuste:
# no se optimiza ni se declara en PARAM_SPACE.
SESSION_CLOSE_HOUR = 17


def _session_id(df):
    # Identificador de sesion (dia calendario) de cada barra. Se obtiene solo
    # de la marca temporal de la propia barra, dato disponible en el
    # instante en que esa barra se forma; no depende de barras futuras.
    return df.index.normalize()


def indicators(df, pos_max):
    sess = _session_id(df)
    grp = df.groupby(sess)

    # Maximo y minimo de la sesion calculados de forma EXPANSIVA (acumulada)
    # dentro de cada dia: en la barra t solo intervienen barras <= t de esa
    # misma sesion. Nunca se usa el high/low de barras posteriores del
    # mismo dia. Solo coincide con el rango COMPLETO del dia quando la
    # barra es la ultima de la sesion, que es la unica en la que se usa
    # para decidir.
    sess_high_exp = grp["high"].cummax()
    sess_low_exp = grp["low"].cummin()

    rango_sess = sess_high_exp - sess_low_exp
    rango_seguro = rango_sess.replace(0.0, np.nan)

    # Posicion del cierre dentro del rango de la sesion conocido hasta esta
    # barra (0 = en el minimo visto hasta ahora, 1 = en el maximo visto
    # hasta ahora). No usa ninguna barra futura.
    close_pos = (df["close"] - sess_low_exp) / rango_seguro
    close_pos = close_pos.fillna(0.5)

    # Marca de "ultima barra horaria de la sesion": depende exclusivamente
    # de la hora de la propia barra (ya conocida al cerrarla), nunca de
    # barras posteriores.
    es_ultima_barra_sesion = (df.index.hour == SESSION_CLOSE_HOUR).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango_sess"] = rango_sess
    out["close_pos"] = close_pos
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion
    out["pos_max"] = float(pos_max)
    return out


def generate_signals(df, pos_max):
    ind = indicators(df, pos_max=pos_max)

    es_ultima = ind["es_ultima_barra_sesion"] > 0.5
    cierre_debil = ind["close_pos"] < pos_max

    entries = (es_ultima & cierre_debil).fillna(False)

    # Primera barra de cada sesion: aquella cuya sesion difiere de la de la
    # barra INMEDIATAMENTE ANTERIOR (shift(1), dato pasado, nunca futuro).
    sess_series = _session_id(df).to_series(index=df.index)
    primera_barra_sesion = sess_series.ne(sess_series.shift(1))
    primera_barra_sesion.iloc[0] = False

    # Salida: apertura de la primera barra de la sesion siguiente a una
    # entrada. Hold fijo por construccion: se desplaza la entrada un paso
    # hacia adelante (siguiente barra cronologica) y se exige ademas que
    # esa barra sea efectivamente el arranque de una nueva sesion.
    exits = entries.shift(1).fillna(False) & primera_barra_sesion

    return entries, exits