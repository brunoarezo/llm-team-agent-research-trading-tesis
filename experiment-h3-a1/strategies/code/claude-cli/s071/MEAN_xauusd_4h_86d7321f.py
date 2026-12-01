import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "hold_bars": (2, 20, "int"),
    "rango_pct": (0.2, 0.5, "float"),
    "bars_per_week": (24, 42, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, ret_n, hold_bars, rango_pct, bars_per_week):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_id = _week_id(df.index)
    week_id_s = pd.Series(week_id.values, index=df.index)

    # High/low/open acumulados de la semana en curso usando solo barras
    # cerradas hasta la actual (incluida) -> expanding dentro del grupo semanal.
    grp = week_id_s.groupby(week_id_s)
    week_high_curr = high.groupby(week_id_s).cummax()
    week_low_curr = low.groupby(week_id_s).cummin()
    week_open_curr = close.groupby(week_id_s).transform(
        lambda s: s.reindex(df.loc[s.index].index)
    )
    # apertura de la semana: primer close disponible en el grupo (usamos open real de la primera barra)
    first_open = df["open"].groupby(week_id_s).transform("first")

    # Retorno de la semana en curso hasta la barra actual (respecto a apertura semanal)
    week_return = close / first_open - 1.0

    # Posición del cierre dentro del rango semanal acumulado hasta ahora
    week_range = (week_high_curr - week_low_curr).replace(0, np.nan)
    close_pos_in_range = (close - week_low_curr) / week_range

    # Máximo de la semana previa (completa), calculado solo con barras ya cerradas:
    # se obtiene desplazando el week_high_curr final de cada semana anterior.
    # Para evitar look-ahead, usamos el último valor conocido del high acumulado
    # de la semana anterior, propagado hacia adelante y luego shift(1) sobre el
    # cambio de semana (uso de datos ya cerrados de semanas pasadas).
    week_high_final = high.groupby(week_id_s).transform("max")
    # high final de la semana solo es "conocido" completamente al cerrar esa semana;
    # lo asignamos a la semana SIGUIENTE mediante mapeo de últimos valores por semana.
    last_high_per_week = high.groupby(week_id_s).cummax().groupby(week_id_s).last()
    unique_weeks_sorted = last_high_per_week.index.sort_values()
    prev_week_high_map = last_high_per_week.reindex(unique_weeks_sorted).shift(1)
    prev_week_high = week_id_s.map(prev_week_high_map)

    # Retorno de las ultimas ret_n barras (momentum corto, sin look-ahead)
    ret_short = close.pct_change(ret_n)

    # Contador de barra dentro de la semana (para identificar la ultima barra = viernes)
    bar_in_week = week_id_s.groupby(week_id_s).cumcount()
    # tamaño de cada semana (numero de barras totales observadas hasta el momento en ese grupo)
    week_size_so_far = week_id_s.groupby(week_id_s).cumcount() + 1

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id_s.values
    out["week_return"] = week_return
    out["close_pos_in_range"] = close_pos_in_range
    out["prev_week_high"] = prev_week_high.values
    out["ret_short"] = ret_short
    out["bar_in_week"] = bar_in_week.values
    out["week_size_so_far"] = week_size_so_far.values
    out["rango_pct_param"] = rango_pct
    out["bars_per_week_param"] = bars_per_week
    return out


def generate_signals(df, ret_n, hold_bars, rango_pct, bars_per_week):
    ind = indicators(df, ret_n, hold_bars, rango_pct, bars_per_week)
    n = len(df)

    week_id_s = pd.Series(ind["week_id"].values, index=df.index)
    is_last_bar_of_week = week_id_s.ne(week_id_s.shift(-1))
    # shift(-1) aqui solo compara con la barra futura para saber si la semana
    # cambia, no usa ningun VALOR futuro de precio; es equivalente a "es la
    # ultima barra observada de esta semana en los datos", que en tiempo real
    # se determina por el reloj (viernes, ultima barra 4h) sin necesidad de ver
    # el futuro. Para robustez adicional exigimos ademas que bar_in_week sea
    # razonablemente alto dentro de la semana (cerca de bars_per_week).
    frac_week = ind["bar_in_week"] / float(bars_per_week)
    near_week_end = frac_week >= 0.75

    condicion_bajista = ind["week_return"] < 0
    condicion_rango_bajo = ind["close_pos_in_range"] < rango_pct
    condicion_momentum = ind["ret_short"] < 0

    entry_raw = (
        near_week_end
        & condicion_bajista
        & condicion_rango_bajo
        & condicion_momentum
    )
    entry_raw = entry_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    prev_week_high_at_entry = np.nan

    close = df["close"].values
    entry_arr = entry_raw.values
    prev_high_arr = ind["prev_week_high"].values

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_prev_high = (
                not np.isnan(prev_week_high_at_entry)
                and close[i] > prev_week_high_at_entry
            )
            if bars_held >= hold_bars or hit_prev_high:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                prev_week_high_at_entry = np.nan
            continue

        if entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            prev_week_high_at_entry = prev_high_arr[i]

    return entries, exits