import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_hist": (10, 80, "int"),
    "lookback_bars": (2, 8, "int"),
    "ratio_act": (0.5, 1.2, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_date(index):
    # Fecha de sesión (día hábil) asociada a cada barra horaria.
    return pd.Series(index.date, index=index)


def indicators(df, ventana_hist, lookback_bars, ratio_act, hold_bars):
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    sess_date = _session_date(idx)

    # Volumen medio histórico por hora del día, rodante sobre ventana_hist
    # observaciones PASADAS de esa misma hora, desfasado 1 día (shift(1)
    # sobre la serie ya agrupada por hora evita usar la barra actual).
    vol_por_hora = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(ventana_hist, min_periods=5).mean()
    )

    # Hora de mínima actividad histórica: para cada barra, comparamos el
    # promedio histórico de SU hora contra el promedio histórico de todas
    # las horas disponibles hasta el momento (reconstruido vía tabla pivote
    # expandida de forma causal).
    pivot_mean = volume.groupby([sess_date, hour]).mean()
    pivot_mean = pivot_mean.unstack(level=-1)  # filas: fecha sesión, cols: hora
    pivot_mean_hist = pivot_mean.shift(1).rolling(ventana_hist, min_periods=5).mean()
    hora_min_dia = pivot_mean_hist.idxmin(axis=1)  # hora con menor volumen medio, por día de sesión

    hora_min_map = hora_min_dia.reindex(sess_date.values)
    hora_min_map.index = idx
    es_hora_minima = (hour == hora_min_map).fillna(False)

    # Retorno de la sesión europea ANTERIOR, ya cerrada (agrupado por fecha
    # de sesión, open->close de ese día, desfasado 1 sesión).
    sess_open = close.groupby(sess_date).transform("first")
    sess_close_per_day = close.groupby(sess_date).last()
    sess_open_per_day = df["open"].groupby(sess_date).first()
    ret_sesion_dia = (sess_close_per_day - sess_open_per_day) / sess_open_per_day
    ret_sesion_prev = ret_sesion_dia.shift(1)
    ret_sesion_prev_map = ret_sesion_prev.reindex(sess_date.values)
    ret_sesion_prev_map.index = idx

    # Retorno acumulado de las últimas lookback_bars barras (causal).
    ret_lookback = close.pct_change(lookback_bars)

    # Actividad relativa de la barra actual vs media de últimas 20 barras
    # (excluyendo la barra actual para no mirar su propio valor futuro-presente
    # de forma sesgada; usamos la media de las 20 previas más la actual
    # dividiendo por la media de 20 cerradas previas, lo cual es correcto pues
    # la barra actual ya está cerrada en este contrato).
    vol_media_20 = volume.rolling(20, min_periods=5).mean()
    ratio_actividad = volume / vol_media_20

    # Rango medio de últimas 20 barras, usado en la salida.
    rango = (df["high"] - df["low"])
    rango_medio_20 = rango.rolling(20, min_periods=5).mean()

    out = pd.DataFrame(index=idx)
    out["vol_por_hora_hist"] = vol_por_hora
    out["es_hora_minima"] = es_hora_minima.astype(float)
    out["ret_sesion_prev"] = ret_sesion_prev_map
    out["ret_lookback"] = ret_lookback
    out["ratio_actividad"] = ratio_actividad
    out["rango_medio_20"] = rango_medio_20
    return out


def generate_signals(df, ventana_hist, lookback_bars, ratio_act, hold_bars):
    ind = indicators(df, ventana_hist, lookback_bars, ratio_act, hold_bars)
    close = df["close"]
    n = len(df)

    cond_hora = ind["es_hora_minima"] > 0.5
    cond_sesion_prev = ind["ret_sesion_prev"] < 0
    cond_lookback = ind["ret_lookback"] < 0
    cond_actividad = ind["ratio_actividad"] < ratio_act

    cond_valida = (
        ind["ret_sesion_prev"].notna()
        & ind["ret_lookback"].notna()
        & ind["ratio_actividad"].notna()
    )

    entries_raw = (
        cond_hora & cond_sesion_prev & cond_lookback & cond_actividad & cond_valida
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_list = np.flatnonzero(entries_raw.to_numpy())
    close_vals = close.to_numpy()
    rango_medio_vals = ind["rango_medio_20"].to_numpy()

    in_position = False
    exit_pending_until = -1
    entry_price = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    entry_set = set(entry_idx_list.tolist())
    while i < n:
        if not in_position and i in entry_set:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            exit_pending_until = min(i + hold_bars, n - 1)
            i += 1
            continue
        if in_position:
            rango_ref = rango_medio_vals[i]
            ret_pos = (close_vals[i] - entry_price) / entry_price if entry_price != 0 else 0.0
            salida_por_objetivo = (
                not np.isnan(rango_ref)
                and entry_price != 0
                and ret_pos > (rango_ref / entry_price)
            )
            salida_por_tiempo = i >= exit_pending_until
            if salida_por_objetivo or salida_por_tiempo:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
        i += 1

    if in_position and n > 0:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits