import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_rango": (1, 4, "int"),
    "umbral_perf": (0.02, 0.5, "float"),
    "barras_min_resto": (1, 5, "int"),
    "hold_max": (1, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_barras_rango, umbral_perf, barras_min_resto, hold_max):
    sess = _session_id(df.index)
    n_barras_rango = int(n_barras_rango)
    barras_min_resto = int(barras_min_resto)

    bar_in_session = sess.groupby(sess).cumcount() if False else None
    # posición de la barra dentro de la sesión (0-indexada), usando solo pasado
    pos_in_session = pd.Series(range(len(df)), index=df.index)
    pos_in_session = pos_in_session.groupby(sess.values).transform(lambda s: range(len(s)))

    # tamaño de cada sesión (conocido barra a barra solo hasta el momento actual,
    # pero el TOTAL de barras de la sesión no se conoce de antemano intradía;
    # para "barras hasta el cierre" usamos el conteo acumulado desde el final
    # solo tras cerrar la sesión -> en su lugar, usamos conteo histórico de
    # tamaño de sesión típico vía el propio avance: no usamos tamaño futuro).
    # Para evitar look-ahead, "barras restantes hasta el final de la sesión"
    # se calcula como: barras_restantes_hoy = (tamaño total de la sesión) - pos - 1.
    # Esto SÍ requeriría conocer el total de barras de la sesión completa, lo
    # que es información futura intradía. Para evitarlo, usamos un conteo fijo
    # de barras por sesión regular basado en el timeframe (rolling histórico),
    # no en la sesión actual: aproximamos "barras restantes" contando hacia atrás
    # desde el cambio de sesión siguiente SOLO una vez transcurrido, lo cual no
    # es posible sin mirar al futuro. En su lugar, usamos un criterio causal:
    # consideramos que la sesión regular tiene un número de barras constante
    # (el más frecuente observado en sesiones PASADAS ya completas), y usamos
    # ese valor fijo como referencia de "barras totales esperadas".
    session_lengths = sess.groupby(sess.values).transform("size")
    # session_lengths aquí es el tamaño REAL de la sesión actual (dato completo
    # de todo el día) -> esto es look-ahead si se usa para decidir dentro del
    # propio día. Lo sustituimos por un valor causal: la moda de tamaños de
    # sesiones ANTERIORES (shift por día), conocida de antemano.
    unique_days = sess.drop_duplicates()
    day_sizes = sess.groupby(sess.values).size()
    day_sizes_sorted = day_sizes.sort_index()
    # tamaño típico = mediana de tamaños de sesiones estrictamente anteriores
    expected_len_by_day = {}
    sizes_so_far = []
    for day, sz in day_sizes_sorted.items():
        if len(sizes_so_far) == 0:
            expected_len_by_day[day] = sz  # primer día: usamos su propio tamaño final solo como fallback inicial
        else:
            expected_len_by_day[day] = float(np.median(sizes_so_far))
        sizes_so_far.append(sz)
    expected_len = sess.map(expected_len_by_day)

    barras_restantes_estimadas = expected_len.values - pos_in_session.values - 1

    # rango de referencia: máximo/mínimo de las primeras n_barras_rango barras
    # CERRADAS de la sesión, propagado (ffill causal) al resto de la sesión.
    is_range_bar = pos_in_session.values < n_barras_rango
    high_range_raw = pd.Series(np.where(is_range_bar, df["high"].values, np.nan), index=df.index)
    low_range_raw = pd.Series(np.where(is_range_bar, df["low"].values, np.nan), index=df.index)

    # máximo/mínimo acumulado dentro de la sesión, solo con barras ya cerradas
    grp = pd.Series(sess.values, index=df.index)
    high_cummax = high_range_raw.groupby(grp).cummax()
    low_cummin = low_range_raw.groupby(grp).cummin()
    range_high = high_cummax.groupby(grp).ffill()
    range_low = low_cummin.groupby(grp).ffill()

    range_width = range_high - range_low
    range_width = range_width.replace(0, np.nan)

    # el rango solo queda "disponible" (cerrado) a partir de la barra siguiente
    # a la última barra que lo formó, es decir, pos_in_session >= n_barras_rango
    rango_disponible = pos_in_session.values >= n_barras_rango

    perforacion = (range_low - df["close"]) / range_width
    perforacion = perforacion.where(rango_disponible, np.nan)

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session.values
    out["barras_restantes_estimadas"] = barras_restantes_estimadas
    out["range_high"] = range_high.values
    out["range_low"] = range_low.values
    out["range_width"] = range_width.values
    out["perforacion"] = perforacion.values
    out["rango_disponible"] = rango_disponible
    return out


def generate_signals(df, n_barras_rango, umbral_perf, barras_min_resto, hold_max):
    n_barras_rango = int(n_barras_rango)
    barras_min_resto = int(barras_min_resto)
    hold_max = int(hold_max)

    ind = indicators(df, n_barras_rango, umbral_perf, barras_min_resto, hold_max)
    sess = _session_id(df.index)
    grp = pd.Series(sess.values, index=df.index)

    close = df["close"]
    range_low = ind["range_low"]
    perforacion = ind["perforacion"]
    rango_disponible = ind["rango_disponible"].values
    barras_restantes = ind["barras_restantes_estimadas"].values

    cond_entrada_base = (
        rango_disponible
        & (perforacion.values > umbral_perf)
        & (barras_restantes >= barras_min_resto)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    sess_values = grp.values
    in_position = False
    entry_bar_idx = -1
    current_sess = None

    for i in range(n):
        if sess_values[i] != current_sess:
            # cambio de sesión: forzar salida si seguía abierta (no overnight)
            if in_position:
                exits[i - 1] = True
            in_position = False
            entry_bar_idx = -1
            current_sess = sess_values[i]

        is_last_bar_of_session = (i == n - 1) or (sess_values[i + 1] != sess_values[i])

        if in_position:
            vuelta_al_rango = close.values[i] > range_low.values[i] if not np.isnan(range_low.values[i]) else False
            hold_cumplido = (i - entry_bar_idx) >= hold_max
            if vuelta_al_rango or hold_cumplido or is_last_bar_of_session:
                exits[i] = True
                in_position = False
                entry_bar_idx = -1
        else:
            if cond_entrada_base[i] and not is_last_bar_of_session:
                entries[i] = True
                in_position = True
                entry_bar_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s