import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_posicion_cierre": (0.3, 0.9, "float"),
    "mult_rango_max": (0.8, 150.0, "float"),
    "hold_barras": (1, 4, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_posicion_cierre, mult_rango_max, hold_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fecha = _session_date(df.index)

    # Máximo y mínimo intradía usando solo barras ya cerradas de la sesión actual
    high_dia = high.groupby(fecha).cummax()
    low_dia = low.groupby(fecha).cummin()

    rango_dia = high_dia - low_dia
    pos_cierre = (close - low_dia) / rango_dia.replace(0.0, np.nan)

    rango_rel = rango_dia / close.replace(0.0, np.nan)

    # Media de los últimos 20 días del rango relativo del CIERRE de sesión
    # (tomamos el último valor de rango_rel de cada día ya cerrado, sin look-ahead)
    es_ultima_barra_dia = fecha != fecha.shift(-1)
    # no podemos usar shift(-1) (futuro). En su lugar detectamos cambio de día
    # comparando con la siguiente fecha vía el propio índice de forma causal:
    # usamos el cambio de fecha respecto a la barra anterior para marcar el
    # cierre de la sesión PREVIA, que es información ya disponible.
    cambia_dia = fecha != fecha.shift(1)

    # Serie de rango relativo "final" de cada sesión: se actualiza con el último
    # valor conocido de rango_rel al cierre de cada sesión previa.
    rango_rel_cierre_sesion = rango_rel.where(cambia_dia.shift(-1).fillna(True))
    # Lo anterior usaría futuro; lo sustituimos por un enfoque robusto:
    # tomamos el rango_rel de la última barra de cada día usando groupby+transform
    ultimo_rango_rel_por_dia = rango_rel.groupby(fecha).transform("last")

    # Para evitar look-ahead en la media móvil de 20 días, construimos una serie
    # a nivel de día con el rango_rel final de cada sesión y la desplazamos.
    df_dia = pd.DataFrame({"fecha": fecha.values, "rango_rel_final": ultimo_rango_rel_por_dia.values})
    rango_rel_por_fecha = df_dia.groupby("fecha")["rango_rel_final"].last()
    media_rango_rel_20 = rango_rel_por_fecha.rolling(20, min_periods=20).mean().shift(1)

    media_rango_rel_mapeada = fecha.map(media_rango_rel_20).astype(float)
    media_rango_rel_mapeada.index = df.index

    ratio_rango = rango_rel / media_rango_rel_mapeada.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["high_dia"] = high_dia
    out["low_dia"] = low_dia
    out["pos_cierre"] = pos_cierre
    out["rango_rel"] = rango_rel
    out["media_rango_rel_20"] = media_rango_rel_mapeada
    out["ratio_rango"] = ratio_rango
    out["es_primera_barra_dia"] = cambia_dia
    return out


def generate_signals(df, umbral_posicion_cierre, mult_rango_max, hold_barras):
    ind = indicators(df, umbral_posicion_cierre, mult_rango_max, hold_barras)
    fecha = _session_date(df.index)
    n = len(df)

    cambia_dia = ind["es_primera_barra_dia"].values
    # última barra de cada sesión = la barra anterior a un cambio de día,
    # o la última barra de todo el dataframe
    es_ultima_barra_dia = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if cambia_dia[i + 1]:
            es_ultima_barra_dia[i] = True
    es_ultima_barra_dia[n - 1] = True

    cond_pos = ind["pos_cierre"].values > umbral_posicion_cierre
    cond_rango = ind["ratio_rango"].values <= mult_rango_max
    cond_rango = np.where(np.isnan(ind["ratio_rango"].values), False, cond_rango)
    cond_pos = np.where(np.isnan(ind["pos_cierre"].values), False, cond_pos)

    entrada_raw = es_ultima_barra_dia & cond_pos & cond_rango

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # índices donde empieza cada nueva sesión (primera barra del día)
    primera_barra_idx = np.where(cambia_dia)[0]
    # añadimos la primera barra del dataframe como inicio de sesión
    if n > 0 and (len(primera_barra_idx) == 0 or primera_barra_idx[0] != 0):
        primera_barra_idx = np.insert(primera_barra_idx, 0, 0)

    fecha_arr = fecha.values
    for i in np.where(entrada_raw)[0]:
        dia_actual = fecha_arr[i]
        # buscar el índice de inicio de la sesión siguiente
        pos_en_lista = np.searchsorted(primera_barra_idx, i, side="right")
        if pos_en_lista >= len(primera_barra_idx):
            continue  # no hay sesión siguiente, descartar señal
        inicio_sesion_siguiente = primera_barra_idx[pos_en_lista]
        idx_salida = inicio_sesion_siguiente + (hold_barras - 1)
        if idx_salida >= n:
            continue  # no hay suficientes barras para salir, descartar
        entries[i] = True
        exits[idx_salida] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s