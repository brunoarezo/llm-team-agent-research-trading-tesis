import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bars_before_close": (1, 4, "int"),
    "worst_k": (0, 2, "int"),
    "umbral_ret": (0.0, 1.0, "float"),
    "hold_bars": (1, 3, "int"),
    "bars_per_session": (6, 8, "int"),
}


def _session_position(df, bars_per_session):
    # Posicion de la barra dentro de la sesion (0 = primera barra del dia)
    day = df.index.normalize()
    day_codes = pd.Series(day, index=df.index)
    grp = day_codes.groupby(day_codes).cumcount()
    return grp


def indicators(df, bars_before_close, worst_k, umbral_ret, hold_bars, bars_per_session):
    close = df["close"]
    day = pd.Series(df.index.normalize(), index=df.index)

    # Posicion dentro de la sesion (0-indexed)
    pos_in_session = day.groupby(day).cumcount()

    # Retorno de la barra actual respecto a la anterior (continuo, no futuro)
    bar_ret = close.pct_change()

    # Retorno "de la sesion en curso ya cerrada": retorno acumulado desde la
    # primera barra observada del dia hasta la barra actual.
    first_close_of_day = close.groupby(day).transform("first")
    session_ret_so_far = close / first_close_of_day - 1.0

    # Dia de la semana (0=lunes,...,6=domingo)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno overnight: close de la ultima barra de un dia -> close de la
    # primera barra del dia siguiente. Lo calculamos a nivel de ultima barra
    # de cada sesion y luego lo "pegamos" al dia siguiente mediante merge por
    # fecha, usando solo informacion ya conocida (shift hacia adelante, no
    # hacia atras).
    last_bar_mask = pos_in_session == pos_in_session.groupby(day).transform("max")
    daily_last_close = close[last_bar_mask]
    daily_last_close.index = day[last_bar_mask].values
    daily_last_close = daily_last_close.sort_index()

    first_bar_mask = pos_in_session == 0
    daily_first_close = close[first_bar_mask]
    daily_first_close.index = day[first_bar_mask].values
    daily_first_close = daily_first_close.sort_index()

    # overnight_ret[dia_t] = first_close(dia_t) / last_close(dia_{t-1}) - 1
    prev_last_close = daily_last_close.shift(1)
    overnight_ret_by_day = daily_first_close / prev_last_close - 1.0
    # Asociamos el overnight ret al dia PREVIO (dia_{t-1}), que es el dia cuyo
    # weekday queremos evaluar como "generador" de ese arrastre overnight.
    overnight_ret_prev_day = pd.Series(
        overnight_ret_by_day.values, index=daily_last_close.index
    )

    weekday_of_day = pd.Series(df.index.dayofweek, index=df.index).groupby(day).first()
    weekday_of_day.index = day.drop_duplicates().sort_values().values if False else weekday_of_day.index

    # Construimos, para cada dia d (indexado por fecha), su weekday.
    unique_days = daily_last_close.index
    wd_series = pd.Series(
        pd.DatetimeIndex(unique_days).dayofweek, index=unique_days
    )

    # DataFrame auxiliar por dia: weekday y overnight_ret generado ese dia
    daily_df = pd.DataFrame({
        "weekday": wd_series,
        "overnight_ret": overnight_ret_prev_day,
    }).sort_index()

    # Media expansiva del overnight_ret para cada weekday, usando SOLO datos
    # de dias estrictamente anteriores (shift(1) antes de la expansion evita
    # usar el propio dia).
    expanding_mean_by_wd = pd.Series(index=daily_df.index, dtype=float)
    for wd in range(5):
        wd_mask = daily_df["weekday"] == wd
        wd_vals = daily_df.loc[wd_mask, "overnight_ret"].shift(1)
        wd_expanding = wd_vals.expanding(min_periods=1).mean()
        expanding_mean_by_wd.loc[wd_mask] = wd_expanding.values

    # Propagamos ese promedio expansivo (calculado a nivel diario) a todas
    # las barras intradia de ese mismo dia, mediante reindex por fecha.
    day_to_meanret = expanding_mean_by_wd.reindex(day.values)
    day_to_meanret.index = df.index
    weekday_expanding_meanret = day_to_meanret

    # Posicion desde el final de la sesion (0 = ultima barra)
    max_pos = pos_in_session.groupby(day).transform("max")
    pos_from_end = max_pos - pos_in_session

    out = pd.DataFrame({
        "bar_ret": bar_ret,
        "session_ret_so_far": session_ret_so_far,
        "weekday": weekday.astype(float),
        "weekday_expanding_meanret": weekday_expanding_meanret,
        "pos_in_session": pos_in_session.astype(float),
        "pos_from_end": pos_from_end.astype(float),
        "max_pos": max_pos.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, bars_before_close, worst_k, umbral_ret, hold_bars, bars_per_session):
    ind = indicators(df, bars_before_close, worst_k, umbral_ret, hold_bars, bars_per_session)

    day = pd.Series(df.index.normalize(), index=df.index)

    # Rankear, dia por dia, los weekdays segun su media expansiva de overnight
    # ret (ya calculada SOLO con pasado). Excluimos los worst_k peores.
    # Para ello, para cada barra necesitamos saber, de entre los 5 weekdays,
    # cuales son los worst_k con menor weekday_expanding_meanret EN ESE
    # MOMENTO (usando el valor expansivo valido para ese dia).
    n = len(df)
    is_excluded = pd.Series(False, index=df.index)

    # Construimos, por dia (fecha), el ranking de los 5 weekdays segun el
    # valor expansivo correspondiente a ese dia. Como el expansivo esta
    # calculado por weekday con su propio historial, y cada dia solo "sabe"
    # el valor de su propio weekday, necesitamos reconstruir el valor
    # expansivo de LOS OTROS weekdays tal como eran conocidos hasta esa fecha.
    daily_idx = day.drop_duplicates().sort_values()
    # Recalculamos la serie diaria de weekday y overnight_ret igual que en
    # indicators, para poder construir el ranking por fecha.
    close = df["close"]
    pos_in_session = day.groupby(day).cumcount()
    last_bar_mask = pos_in_session == pos_in_session.groupby(day).transform("max")
    first_bar_mask = pos_in_session == 0

    daily_last_close = close[last_bar_mask]
    daily_last_close.index = day[last_bar_mask].values
    daily_last_close = daily_last_close.sort_index()

    daily_first_close = close[first_bar_mask]
    daily_first_close.index = day[first_bar_mask].values
    daily_first_close = daily_first_close.sort_index()

    prev_last_close = daily_last_close.shift(1)
    overnight_ret_by_day = daily_first_close / prev_last_close - 1.0
    overnight_ret_prev_day = pd.Series(overnight_ret_by_day.values, index=daily_last_close.index).sort_index()

    wd_series = pd.Series(pd.DatetimeIndex(overnight_ret_prev_day.index).dayofweek, index=overnight_ret_prev_day.index)

    daily_df = pd.DataFrame({
        "weekday": wd_series,
        "overnight_ret": overnight_ret_prev_day,
    }).sort_index()

    # Para cada weekday mantenemos una media expansiva actualizable que solo
    # usa valores de dias estrictamente anteriores a la fecha evaluada.
    running_sum = {wd: 0.0 for wd in range(7)}
    running_count = {wd: 0 for wd in range(7)}
    current_mean = {wd: np.nan for wd in range(7)}

    excluded_set_by_date = {}
    for dt in daily_df.index:
        wd = int(daily_df.loc[dt, "weekday"])
        # Ranking ANTES de actualizar con el dia de hoy (solo pasado).
        means = {w: current_mean[w] for w in range(5) if not np.isnan(current_mean[w])}
        if len(means) >= 1:
            sorted_wds = sorted(means.items(), key=lambda kv: kv[1])
            worst_set = set(w for w, _ in sorted_wds[:worst_k]) if worst_k > 0 else set()
        else:
            worst_set = set()
        excluded_set_by_date[dt] = worst_set

        # Actualizar la media expansiva del weekday de hoy con el overnight
        # ret generado hoy (quedara disponible para dias futuros).
        ret_today = daily_df.loc[dt, "overnight_ret"]
        if not np.isnan(ret_today):
            running_sum[wd] += ret_today
            running_count[wd] += 1
            current_mean[wd] = running_sum[wd] / running_count[wd]

    excluded_today = day.map(lambda d: wd_in_excluded(d, excluded_set_by_date))

    def wd_in_excluded(d, excl_map):
        wd = d.dayofweek
        s = excl_map.get(d, set())
        return wd in s

    excluded_today = day.apply(lambda d: d.dayofweek in excluded_set_by_date.get(d, set()))

    not_excluded = ~excluded_today

    # Condicion de entrada: barra penultima/ultima de la sesion, dia no
    # excluido, y retorno de la sesion en curso por debajo del umbral.
    is_entry_bar = ind["pos_from_end"] == (bars_before_close - 1)
    ret_ok = ind["session_ret_so_far"] < umbral_ret

    entries = is_entry_bar & not_excluded.values & ret_ok
    entries = entries.fillna(False)

    # Salida: hold_bars barras de trading despues de la entrada (conteo de
    # barras reales, no calendario), usando un contador simple hacia
    # adelante sin usar informacion futura (solo cuenta barras transcurridas
    # desde una entrada ya ocurrida).
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits