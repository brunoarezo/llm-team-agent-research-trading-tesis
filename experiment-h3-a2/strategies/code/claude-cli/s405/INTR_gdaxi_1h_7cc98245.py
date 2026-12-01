import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_debilidad": (10, 50, "int"),
    "vent_sesiones": (20, 120, "int"),
    "hold_bars": (1, 8, "int"),
}

_HORA_ENTRADA = 16
_HORA_PRIMER_BAR = 9


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, pct_debilidad, vent_sesiones, hold_bars):
    idx = df.index
    sess_date = _session_date(idx)
    hours = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["sess_date"] = sess_date.values
    out["hour"] = hours.values

    # open/close por sesión, calculado solo con barras ya conocidas de esa fecha
    sess_open = df.groupby(sess_date)["open"].transform("first")
    sess_close_last = df.groupby(sess_date)["close"].transform("last")

    # retorno de sesión completa (close del ultimo bar / open del primer bar)
    sess_return_full = sess_close_last / sess_open - 1.0

    # mapear el retorno de sesion d-1 disponible para la sesion d:
    # construimos una tabla por fecha de sesion -> retorno completo de esa sesion
    unique_dates = pd.Index(sorted(set(sess_date.values)))
    ret_by_date = {}
    for d in unique_dates:
        mask = sess_date.values == d
        o = df["open"].values[mask][0]
        c = df["close"].values[mask][-1]
        ret_by_date[d] = c / o - 1.0
    ret_series_by_date = pd.Series(ret_by_date).sort_index()

    # retorno de la sesion anterior (d-1) para cada fecha de sesion d
    prev_ret_map = ret_series_by_date.shift(1)

    # percentil rolling de los retornos de sesion de las ultimas vent_sesiones sesiones
    # (usando solo sesiones anteriores, ya cerradas)
    pct_rank_map = ret_series_by_date.shift(1).rolling(
        window=vent_sesiones, min_periods=max(5, vent_sesiones // 3)
    ).apply(lambda s: (s[-1] <= np.percentile(s[:-1], pct_debilidad)) if len(s) > 1 else np.nan, raw=True)

    # el apply anterior es complicado y propenso a errores; en su lugar calculamos
    # directamente el percentil del retorno de d-1 dentro de la ventana de sesiones previas
    prev_rets = ret_series_by_date.shift(1)
    thresh_map = prev_rets.rolling(window=vent_sesiones, min_periods=max(5, vent_sesiones // 3)).quantile(
        pct_debilidad / 100.0
    )

    debil_flag_by_date = (prev_rets < 0) & (prev_rets <= thresh_map)

    out["prev_sess_return"] = out["sess_date"].map(prev_rets)
    out["prev_sess_thresh"] = out["sess_date"].map(thresh_map)
    out["debilidad_sesion_previa"] = out["sess_date"].map(debil_flag_by_date).astype(bool)

    # media de los closes de las barras de la sesion actual YA CERRADAS (sin incluir la barra actual)
    grp_close = df.groupby(sess_date)["close"]
    cum_sum_prev = grp_close.apply(lambda s: s.shift(1).expanding().sum())
    cum_cnt_prev = grp_close.apply(lambda s: s.shift(1).expanding().count())
    # alinear índices (apply con groupby puede devolver multiindex en algunas versiones)
    cum_sum_prev = cum_sum_prev.reset_index(level=0, drop=True).reindex(idx)
    cum_cnt_prev = cum_cnt_prev.reset_index(level=0, drop=True).reindex(idx)
    mean_close_sesion_actual = cum_sum_prev / cum_cnt_prev

    out["mean_close_sesion_actual"] = mean_close_sesion_actual.values

    out["es_hora_entrada"] = (out["hour"] == _HORA_ENTRADA)

    return out


def generate_signals(df, pct_debilidad, vent_sesiones, hold_bars):
    ind = indicators(df, pct_debilidad, vent_sesiones, hold_bars)

    close = df["close"]
    n = len(df)

    cond_debilidad = ind["debilidad_sesion_previa"].to_numpy()
    cond_hora = ind["es_hora_entrada"].to_numpy()
    cond_close_bajo_media = (close.to_numpy() < ind["mean_close_sesion_actual"].to_numpy())

    entries_arr = cond_debilidad & cond_hora & cond_close_bajo_media
    entries_arr = np.where(np.isnan(ind["mean_close_sesion_actual"].to_numpy()), False, entries_arr)
    entries_arr = np.asarray(entries_arr, dtype=bool)

    sess_date_vals = ind["sess_date"].to_numpy()
    mean_close_vals = ind["mean_close_sesion_actual"].to_numpy()
    close_vals = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    # construir mapa fecha -> indices (orden temporal) para saber limites de sesion
    unique_dates_sorted = sorted(set(sess_date_vals))
    date_to_pos = {d: i for i, d in enumerate(unique_dates_sorted)}
    # indices donde cambia la sesion (ultimo indice de cada sesion)
    last_idx_of_session = {}
    for i in range(n):
        last_idx_of_session[sess_date_vals[i]] = i

    entry_indices = np.where(entries_arr)[0]

    for ei in entry_indices:
        entry_date = sess_date_vals[ei]
        entry_date_pos = date_to_pos[entry_date]
        if entry_date_pos + 1 >= len(unique_dates_sorted):
            # no hay sesion siguiente: forzar salida al final de la sesion de entrada
            exit_idx = last_idx_of_session[entry_date]
            exits_arr[exit_idx] = True
            continue

        next_date = unique_dates_sorted[entry_date_pos + 1]
        next_session_last_idx = last_idx_of_session[next_date]

        # media de closes de la sesion de ENTRADA (valor final, una vez cerrada) para
        # la condicion de "toma de la concesion recuperada": usamos la media disponible
        # en cada barra posterior (mean_close_sesion_actual de la sesion de entrada,
        # que se congela con el ultimo valor calculado dentro de esa sesion)
        entry_session_last_idx = last_idx_of_session[entry_date]
        ref_mean = mean_close_vals[entry_session_last_idx]
        if np.isnan(ref_mean):
            ref_mean = mean_close_vals[ei]

        max_idx = min(ei + hold_bars, next_session_last_idx)

        exit_chosen = None
        for j in range(ei + 1, max_idx + 1):
            if not np.isnan(ref_mean) and close_vals[j] > ref_mean:
                exit_chosen = j
                break
        if exit_chosen is None:
            exit_chosen = max_idx

        exits_arr[exit_chosen] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits