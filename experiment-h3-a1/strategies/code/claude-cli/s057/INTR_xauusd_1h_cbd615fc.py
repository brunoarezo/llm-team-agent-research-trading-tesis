import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_horas": (1, 8, "int"),
    "umbral_ret": (0.001, 0.02, "float"),
    "hold_bars": (2, 24, "int"),
}


def _weekly_prev_close_return(df):
    """
    Calcula, para cada barra, el retorno de la semana de calendario previa
    ya cerrada (cierre del viernes vs cierre del viernes anterior), usando
    solo información disponible hasta la barra actual (sin datos futuros).
    """
    idx = df.index
    iso = idx.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id = pd.Series(week_id.values, index=idx)

    # Cierre de la última barra observada de cada semana (se conoce recien
    # al pasar a la semana siguiente, por eso se usa shift(1) sobre el
    # mapeo semana->último_cierre expandido a nivel de barra).
    close = df["close"]

    # Para cada semana, el último cierre visto hasta el momento (expanding
    # dentro de la semana). Al cambiar de semana, ese valor queda fijo como
    # "cierre final" de la semana anterior.
    last_close_in_week = close.groupby(week_id).transform("last")

    # Detectar cambios de semana: en la primera barra de cada nueva semana,
    # el "cierre de la semana anterior" es el last_close_in_week de la
    # semana anterior (dato ya materializado, disponible desde el inicio
    # de la semana actual).
    week_change = week_id.ne(week_id.shift(1))

    # Serie de cierres finales por semana, tomada solo en la última barra
    # de cada semana, luego propagada hacia adelante (ffill), y finalmente
    # desplazada una barra para no incluir la propia barra de cambio con
    # datos aun no cerrados de esa misma semana previa en el momento exacto
    # de cambio (usamos el valor ya conocido antes del cambio).
    weekly_final_close = last_close_in_week.where(
        idx == idx.to_series().groupby(week_id.values).transform("last")
    )
    weekly_final_close = weekly_final_close.ffill()

    # El retorno de la semana previa se define comparando el último cierre
    # final conocido (semana N-1) contra el penúltimo cierre final conocido
    # (semana N-2). Para ello construimos la serie de cierres finales por
    # semana distinta (uno por semana) y calculamos su retorno, luego lo
    # propagamos hacia adelante alineado por barra.
    week_final_by_week = weekly_final_close.groupby(week_id).transform("last")
    # Serie única de cierres finales indexada por week_id (orden temporal).
    unique_week_closes = week_final_by_week.groupby(week_id).last()
    unique_week_closes = unique_week_closes.sort_index()
    prev_week_ret_by_week = unique_week_closes.pct_change()

    # Mapear el retorno de "la semana que acaba de cerrar antes de la
    # semana actual" a cada barra de la semana actual: para la semana
    # actual W, el retorno relevante es prev_week_ret_by_week en la
    # posición de la semana W-1 (ya cerrada), es decir, un shift de 1
    # dentro de la serie ordenada de semanas.
    ret_shifted = prev_week_ret_by_week.shift(1)

    result = week_id.map(ret_shifted)
    result.index = idx
    return result


def indicators(df, n_horas, umbral_ret, hold_bars):
    idx = df.index
    is_monday = pd.Series(idx.dayofweek == 0, index=idx)
    is_tuesday = pd.Series(idx.dayofweek == 1, index=idx)

    # Hora dentro de la sesión (posición ordinal de la barra dentro del día
    # de negociación, contando desde 0), usada para acotar las "primeras
    # n_horas" del lunes.
    date_only = pd.Series(idx.date, index=idx)
    bar_pos_in_day = pd.Series(idx, index=idx).groupby(date_only).cumcount()

    prev_week_ret = _weekly_prev_close_return(df)

    out = pd.DataFrame(index=idx)
    out["is_monday"] = is_monday.astype(float)
    out["is_tuesday"] = is_tuesday.astype(float)
    out["bar_pos_in_day"] = bar_pos_in_day.astype(float)
    out["prev_week_return"] = prev_week_ret.astype(float)
    return out


def generate_signals(df, n_horas, umbral_ret, hold_bars):
    ind = indicators(df, n_horas, umbral_ret, hold_bars)

    is_monday = ind["is_monday"] > 0.5
    is_tuesday = ind["is_tuesday"] > 0.5
    within_first_hours = ind["bar_pos_in_day"] < n_horas
    weak_prev_week = ind["prev_week_return"] < -umbral_ret

    entries = (is_monday & within_first_hours & weak_prev_week).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    idx = df.index
    date_only = pd.Series(idx.date, index=idx)

    for pos in entry_positions:
        entry_time = idx[pos]
        # Salida por tiempo: hold_bars barras después de la entrada.
        time_exit_pos = pos + hold_bars

        # Salida por fin de martes: primera barra cuyo día sea posterior
        # al martes de esa misma semana (o última barra del martes si no
        # hay barra del miércoles disponible, se usa el corte por día).
        tuesday_date = None
        # Buscar el martes correspondiente a esta semana de la entrada.
        for j in range(pos, min(pos + 200, n)):
            if idx[j].dayofweek == 1:
                tuesday_date = date_only.iloc[j]
                break

        if tuesday_date is not None:
            tuesday_positions = np.flatnonzero(
                (date_only.values == tuesday_date)
            )
            if len(tuesday_positions) > 0:
                tuesday_close_pos = tuesday_positions[-1]
            else:
                tuesday_close_pos = n - 1
        else:
            tuesday_close_pos = n - 1

        exit_pos = min(time_exit_pos, tuesday_close_pos)
        exit_pos = min(exit_pos, n - 1)

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif exit_pos == pos and pos == n - 1:
            exits.iloc[pos] = True

    return entries, exits