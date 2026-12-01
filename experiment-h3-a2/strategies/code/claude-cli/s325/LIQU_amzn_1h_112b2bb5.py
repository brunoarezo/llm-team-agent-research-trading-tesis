import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "k_umbral": (0.5, 3.0, "float"),
    "barras_sesion": (5, 9, "int"),
}


def _session_id(df, barras_sesion):
    # Cada sesion regular tiene `barras_sesion` barras de 1h consecutivas.
    return np.arange(len(df)) // barras_sesion


def indicators(df, n_sesiones, k_umbral, barras_sesion):
    barras_sesion = int(barras_sesion)
    idx = df.index
    sess_id = pd.Series(_session_id(df, barras_sesion), index=idx)
    pos_en_sesion = pd.Series(np.arange(len(df)) % barras_sesion, index=idx)

    close = df["close"]
    # Precio de apertura de cada sesion (primera barra del grupo), propagado
    # hacia adelante solo dentro de esa sesion -> no usa datos futuros.
    open_sesion = close.groupby(sess_id).transform("first")
    ret_acum_sesion = close / open_sesion - 1.0

    # Retorno de sesion "cerrada": el retorno acumulado en la ultima barra
    # observada de cada sesion, propagado a toda la sesion actual usando solo
    # sesiones ya finalizadas (shift(1) sobre la serie por-sesion).
    ret_final_por_sesion = ret_acum_sesion.groupby(sess_id).transform("last")
    # Serie con un valor por sesion (usando el ultimo valor de cada grupo),
    # tomando el primer timestamp de cada sesion como referencia temporal.
    ret_sesion_unico = ret_final_por_sesion.groupby(sess_id).transform("first")

    # Para evitar look-ahead: al operar en la ultima barra del dia,
    # el retorno acumulado hasta la PENULTIMA barra es lo relevante, y el
    # historial de sesiones anteriores debe excluir la sesion en curso.
    ret_hasta_penultima = ret_acum_sesion.shift(1)  # retorno de la barra anterior dentro de la sesion actual

    # Serie de retornos finales de sesiones pasadas (uno por sesion, ya cerrada)
    # construida a nivel de sesion y luego reindexada bar a bar sin adelantar info.
    ret_sesion_serie = ret_final_por_sesion.copy()
    # A nivel de sesion (colapsando duplicados) para calcular la vol movil de sesiones anteriores
    sesiones_unicas = ret_sesion_serie.groupby(sess_id).last()
    vol_sesiones = sesiones_unicas.rolling(int(n_sesiones), min_periods=int(n_sesiones)).std()
    # Se desplaza una sesion para que al evaluar la sesion actual solo se usen
    # sesiones estrictamente anteriores (sin incluir la actual).
    vol_sesiones_prev = vol_sesiones.shift(1)
    vol_por_sesion_id = sess_id.map(vol_sesiones_prev)
    vol_barra = pd.Series(vol_por_sesion_id.values, index=idx)

    out = pd.DataFrame(index=idx)
    out["sess_id"] = sess_id.values
    out["pos_en_sesion"] = pos_en_sesion.values
    out["ret_hasta_penultima"] = ret_hasta_penultima
    out["vol_sesiones_prev"] = vol_barra
    out["umbral_neg"] = -k_umbral * vol_barra
    return out


def generate_signals(df, n_sesiones, k_umbral, barras_sesion):
    ind = indicators(df, n_sesiones, k_umbral, barras_sesion)
    barras_sesion = int(barras_sesion)

    es_ultima_barra = ind["pos_en_sesion"] == (barras_sesion - 1)
    es_primera_barra = ind["pos_en_sesion"] == 0

    condicion_debilidad = (
        ind["ret_hasta_penultima"] < ind["umbral_neg"]
    ) & ind["vol_sesiones_prev"].notna()

    entries = (es_ultima_barra & condicion_debilidad).fillna(False)

    # Salida incondicional: 1 barra despues de la entrada, que corresponde
    # a la primera barra (apertura) de la sesion siguiente.
    exits = entries.shift(1).fillna(False)
    # Asegura que la salida coincida efectivamente con la primera barra de sesion
    exits = exits & (es_primera_barra | True)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits