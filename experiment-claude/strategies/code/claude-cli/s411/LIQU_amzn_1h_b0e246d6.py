import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.002, 0.015, "float"),
    "rango_mult": (0.8, 2.5, "float"),
    "n_ref": (5, 50, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_day(index):
    # Fecha calendario de cada barra, usada para agrupar por sesión.
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, rango_mult, n_ref, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day = _session_day(df.index)

    # Posición de la barra dentro de su día (0 = primera barra), usando solo
    # información ya conocida hasta la barra actual (cuenta acumulada).
    bar_pos_in_day = day.groupby(day).cumcount()

    # Es la primera barra del día (close ya conocido en ese momento).
    is_first_bar = bar_pos_in_day == 0

    # Cierre previo de sesión: el cierre de la barra inmediatamente anterior
    # a la primera barra del día actual, es decir close.shift(1) evaluado
    # solo en las filas que son primera barra. No usa información futura.
    prev_close_at_open = close.shift(1)

    # Gap de apertura, solo tiene sentido en la primera barra del día.
    gap = open_ / prev_close_at_open - 1.0

    # Rango relativo de la barra actual.
    rango = (high - low) / open_

    # Para comparar el rango de "la primera barra" contra su propia media
    # histórica, construimos una serie que solo tiene valor en las barras
    # que son primera-del-dia, y el resto NaN; luego hacemos rolling mean
    # causal (shift(1) para no incluir la barra actual) sobre esa serie
    # ffillada. Todo usa exclusivamente barras pasadas.
    rango_first_only = rango.where(is_first_bar)
    rango_first_ffill = rango_first_only.ffill()
    rango_first_media = rango_first_ffill.shift(1).rolling(
        window=n_ref, min_periods=max(2, n_ref // 2)
    ).mean()

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["rango"] = rango
    out["rango_media_ref"] = rango_first_media
    out["is_first_bar"] = is_first_bar
    out["bar_pos_in_day"] = bar_pos_in_day
    out["midpoint"] = midpoint
    out["prev_close_at_open"] = prev_close_at_open
    return out


def generate_signals(df, gap_min, rango_mult, n_ref, hold_bars):
    ind = indicators(df, gap_min, rango_mult, n_ref, hold_bars)
    close = df["close"]
    day = _session_day(df.index)

    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    rango = ind["rango"]
    rango_media_ref = ind["rango_media_ref"]
    midpoint = ind["midpoint"]
    prev_close_at_open = ind["prev_close_at_open"]
    bar_pos_in_day = ind["bar_pos_in_day"]

    cond_gap = gap < -gap_min
    cond_rango = rango > (rango_mult * rango_media_ref)
    cond_dominio_vendedor = close < midpoint

    entry_cond = is_first_bar & cond_gap & cond_rango & cond_dominio_vendedor
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_values = day.values
    close_values = close.values
    prev_close_values = prev_close_at_open.values
    entry_idx = np.flatnonzero(entry_cond.values)

    # Máscara de "última barra del día": se determina mirando hacia atrás,
    # comparando el día de cada barra con el día de la barra siguiente ya
    # observada en la iteración secuencial de más abajo (no se usa .shift(-1)
    # ni ningún acceso a futuro: se recorre barra por barra en orden y se
    # decide el cierre de posición en tiempo real según el día de la barra
    # actual frente al día de la última barra procesada de esa sesión).

    active_entry_day = None
    active_entry_pos = None
    active_entry_prev_close = None

    for i in range(n):
        if active_entry_pos is not None:
            cur_day = day_values[i]
            bars_held = i - active_entry_pos
            session_changed = cur_day != active_entry_day

            if session_changed:
                # La sesión de entrada ya terminó: la salida quedó marcada
                # en la última barra procesada de esa sesión (ver abajo).
                active_entry_pos = None
                active_entry_day = None
                active_entry_prev_close = None
            else:
                reached_hold = bars_held >= hold_bars
                gap_closed = close_values[i] >= active_entry_prev_close
                if reached_hold or gap_closed:
                    exits.iloc[i] = True
                    active_entry_pos = None
                    active_entry_day = None
                    active_entry_prev_close = None
                elif i == n - 1:
                    exits.iloc[i] = True

        if active_entry_pos is None and entry_cond.iloc[i]:
            entries.iloc[i] = True
            active_entry_pos = i
            active_entry_day = day_values[i]
            active_entry_prev_close = prev_close_values[i]

    # Si quedó una posición abierta al final de los datos (última barra del
    # último día sin haber cerrado), se fuerza el cierre en la última barra
    # disponible, sin mirar nada posterior.
    if active_entry_pos is not None:
        exits.iloc[n - 1] = True

    return entries, exits