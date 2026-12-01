import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 1, "int"),        # 0=lunes, 1=martes (arranque de semana)
    "hora_entrada": (6, 11, "int"),     # ventana europea (hora del índice, UTC aprox)
    "ret_max": (0.003, 0.015, "float"), # umbral de "cierre contenido" semana previa
    "hold_bars": (2, 12, "int"),        # barras (horas) en la posición
}


def _weekly_prev_return(df):
    """
    Para cada barra, calcula el retorno absoluto de la última semana ISO
    completamente cerrada (viernes vs viernes anterior), usando solo
    información disponible antes de la barra actual (sin look-ahead).
    """
    idx = df.index
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    close = df["close"].values
    n = len(df)

    # Último close de cada semana calendario, conocido solo una vez que
    # la semana ha terminado (es decir, cuando cambia el week_id).
    last_close_of_week = {}
    week_close_ret = {}  # week_id -> retorno abs vs semana anterior (calculado al cerrar esa semana)

    prev_week_last_close = None
    prev_week_id = None

    out = np.full(n, np.nan)

    current_week_id = week_id[0]
    current_week_last_close = close[0]

    for i in range(n):
        wid = week_id[i]
        if wid != current_week_id:
            # la semana 'current_week_id' ha cerrado; su último close conocido
            # es current_week_last_close (de la barra anterior)
            last_close_of_week[current_week_id] = current_week_last_close
            if prev_week_id is not None and prev_week_id in last_close_of_week:
                pass
            if current_week_id - 1 >= 0:
                pass
            # calcular retorno de la semana que acaba de cerrar respecto a la anterior
            if prev_week_last_close is not None:
                if prev_week_last_close != 0 and not np.isnan(prev_week_last_close):
                    ret = abs(current_week_last_close / prev_week_last_close - 1.0)
                else:
                    ret = np.nan
                week_close_ret[current_week_id] = ret
            prev_week_last_close = current_week_last_close
            prev_week_id = current_week_id
            current_week_id = wid
            current_week_last_close = close[i]
        else:
            current_week_last_close = close[i]

        # el valor asignado a la barra i es el retorno de la ÚLTIMA semana
        # ya cerrada antes de esta barra (prev_week_id ya cerrado y con
        # su retorno calculado respecto a la semana anterior a él)
        if prev_week_id is not None and prev_week_id in week_close_ret:
            out[i] = week_close_ret[prev_week_id]

    return pd.Series(out, index=idx)


def indicators(df, dia_semana, hora_entrada, ret_max, hold_bars):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    prev_week_ret = _weekly_prev_return(df)

    is_target_day = (weekday == dia_semana)
    is_target_hour = (hour == hora_entrada)
    contained_close = prev_week_ret < ret_max

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["prev_week_abs_return"] = prev_week_ret
    out["is_target_day"] = is_target_day.astype(float)
    out["is_target_hour"] = is_target_hour.astype(float)
    out["contained_close_filter"] = contained_close.astype(float)
    out["setup_active"] = (is_target_day & is_target_hour & contained_close).astype(float)
    return out


def generate_signals(df, dia_semana, hora_entrada, ret_max, hold_bars):
    ind = indicators(df, dia_semana, hora_entrada, ret_max, hold_bars)

    entries = ind["setup_active"].fillna(0).astype(bool)
    entries = entries.reindex(df.index, fill_value=False)

    n = len(df)
    entry_positions = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits