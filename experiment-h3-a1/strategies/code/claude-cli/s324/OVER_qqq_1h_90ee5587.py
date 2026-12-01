import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "frac_rango": (0.1, 0.5, "float"),
    "hold_bars": (1, 6, "int"),
    "bars_per_session": (5, 8, "int"),
}


def _session_id(df):
    # Agrupa las barras por día calendario de la sesión regular.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, frac_rango, hold_bars, bars_per_session):
    session = _session_id(df)

    # High/low acumulados de la sesión SOLO con barras ya cerradas hasta el momento
    # (sin mirar el resto del día), usando groupby + cummax/cummin.
    sess_high = df.groupby(session)["high"].cummax()
    sess_low = df.groupby(session)["low"].cummin()

    rango = sess_high - sess_low
    pos_en_rango = (df["close"] - sess_low) / rango.replace(0.0, np.nan)

    # Contador de barra dentro de la sesión (1 = primera barra del día, etc.)
    bar_idx_in_session = df.groupby(session).cumcount() + 1
    # Tamaño total de barras que tendrá cada sesión, conocido solo al final del día;
    # para identificar "última barra de la sesión" sin mirar al futuro usamos
    # bars_per_session como parámetro (nº esperado de barras por sesión regular).
    es_ultima_barra_sesion = bar_idx_in_session >= bars_per_session

    out = pd.DataFrame(index=df.index)
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    out["rango_sesion"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["bar_idx_in_session"] = bar_idx_in_session
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    return out


def generate_signals(df, frac_rango, hold_bars, bars_per_session):
    ind = indicators(df, frac_rango, hold_bars, bars_per_session)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_ultima = ind["es_ultima_barra_sesion"].astype(bool).values
    pos_en_rango = ind["pos_en_rango"].values
    bar_idx = ind["bar_idx_in_session"].values

    entry_condition = es_ultima & (pos_en_rango < frac_rango) & ~np.isnan(pos_en_rango)

    # Para cada entrada candidata (última barra de la sesión con cierre débil),
    # buscamos hacia adelante la barra número `hold_bars` de la sesión SIGUIENTE
    # para marcar la salida, sin usar shift(-n) global: recorremos con índices
    # explícitos hacia adelante, que es información solo disponible una vez
    # llegada esa barra futura en tiempo real (la entrada se decide en la barra
    # actual, la salida se ejecuta cuando esa barra futura efectivamente llega).
    idx_positions = np.arange(n)

    for i in idx_positions[entry_condition]:
        entries.iloc[i] = True

        # Buscar la primera barra futura que pertenezca a una sesión distinta
        # (inicio de la sesión siguiente) y contar hold_bars barras dentro de ella.
        j = i + 1
        # avanzar hasta el inicio de la siguiente sesión
        while j < n and bar_idx[j] != 1:
            j += 1
        if j >= n:
            # no hay sesión siguiente disponible en los datos: forzar salida
            # en la última barra disponible (protección de fin de datos)
            exits.iloc[n - 1] = True
            continue

        exit_pos = j + (hold_bars - 1)

        # Salida forzada si transcurre más de un día hábil en posición:
        # limitar la salida a no exceder el final de la sesión siguiente.
        # Buscamos dónde termina esa sesión siguiente (última barra con bar_idx
        # creciente antes de que vuelva a reiniciar a 1, o fin de datos).
        k = j
        while k + 1 < n and bar_idx[k + 1] != 1:
            k += 1
        max_exit = k  # última barra de la sesión siguiente

        if exit_pos > max_exit:
            exit_pos = max_exit
        if exit_pos < j:
            exit_pos = j

        exits.iloc[exit_pos] = True

    return entries, exits