import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "umbral_ret": (0.002, 0.02, "float"),
    "hold_bars": (3, 15, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _session_id(index):
    # Identificador de sesión europea: cambia cada vez que la hora es 08:00
    # (o al inicio de la serie). Barras entre 08:00 y 17:00 pertenecen a la
    # misma sesión que la barra de 08:00 que las precede.
    hours = index.hour
    is_session_hour = (hours >= 8) & (hours <= 17)
    new_day = pd.Series(index.date, index=index)
    # id compuesto por fecha (cada día solo tiene una sesión europea)
    sid = new_day.astype(str)
    sid = sid.where(is_session_hour, other=np.nan)
    return sid, is_session_hour


def indicators(df, n_sesiones, umbral_ret, hold_bars, stop_atr):
    idx = df.index
    sid, is_session_hour = _session_id(idx)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- True range y ATR de 24 barras (todo causal) ---
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    n = len(df)
    session_range_rel = pd.Series(np.nan, index=idx)  # rango relativo de la sesion, asignado en su ultima barra
    session_median_prev = pd.Series(np.nan, index=idx)  # mediana de rango de las n_sesiones sesiones cerradas anteriores
    session_cum_ret = pd.Series(np.nan, index=idx)  # retorno acumulado desde apertura de sesion actual hasta la barra
    is_last_bar_session = pd.Series(False, index=idx)  # marca la ultima barra observada de cada sesion, actualizada barra a barra

    closed_session_ranges = []  # rangos relativos de sesiones ya completamente cerradas, en orden cronologico

    cur_sid = None
    cur_high = -np.inf
    cur_low = np.inf
    cur_open = np.nan

    sid_vals = sid.values
    hi_vals = high.values
    lo_vals = low.values
    op_vals = open_.values
    cl_vals = close.values

    for i in range(n):
        s = sid_vals[i]
        if isinstance(s, float) and np.isnan(s):
            # barra fuera de la sesion europea: si habia una sesion abierta, se cierra aqui
            if cur_sid is not None:
                rr = (cur_high - cur_low) / cl_vals[i - 1] if i - 1 >= 0 else np.nan
                closed_session_ranges.append(rr)
                cur_sid = None
                cur_high = -np.inf
                cur_low = np.inf
                cur_open = np.nan
            continue

        if s != cur_sid:
            # nueva sesion: si habia una anterior abierta, cerrarla (dato usa la ultima barra de esa sesion previa)
            if cur_sid is not None:
                rr = (cur_high - cur_low) / cl_vals[i - 1]
                closed_session_ranges.append(rr)
            cur_sid = s
            cur_high = hi_vals[i]
            cur_low = lo_vals[i]
            cur_open = op_vals[i]
        else:
            cur_high = max(cur_high, hi_vals[i])
            cur_low = min(cur_low, lo_vals[i])

        # mediana de las n_sesiones sesiones YA cerradas antes de la actual (excluye la actual, aun en curso)
        if len(closed_session_ranges) >= 1:
            hist = closed_session_ranges[-n_sesiones:]
            session_median_prev.iloc[i] = np.median(hist)

        # retorno acumulado desde la apertura de la sesion actual (causal, solo barras ya cerradas hasta i)
        if cur_open != 0 and not np.isnan(cur_open):
            session_cum_ret.iloc[i] = (cl_vals[i] - cur_open) / cur_open

    # rango relativo de la ULTIMA sesion cerrada, propagado hacia adelante (ffill) para uso en la sesion en curso
    # se construye a partir de los cierres de sesion detectados arriba: usamos session_median_prev como proxy causal
    # (ya excluye la sesion en curso). Para exponer el "rango de la ultima sesion cerrada" per se:
    last_closed_range = pd.Series(np.nan, index=idx)
    cur_sid2 = None
    last_val = np.nan
    for i in range(n):
        s = sid_vals[i]
        if isinstance(s, float) and np.isnan(s):
            last_closed_range.iloc[i] = last_val
            continue
        if s != cur_sid2:
            if cur_sid2 is not None and len(closed_session_ranges) > 0:
                pass
            cur_sid2 = s
        last_closed_range.iloc[i] = last_val
        if i + 1 < n:
            pass
    # actualizar last_val en los cierres reales de sesion (recorrido simple adicional)
    cur_sid3 = None
    cur_high3 = -np.inf
    cur_low3 = np.inf
    last_val = np.nan
    vals = np.full(n, np.nan)
    for i in range(n):
        s = sid_vals[i]
        vals[i] = last_val
        if isinstance(s, float) and np.isnan(s):
            if cur_sid3 is not None:
                last_val = (cur_high3 - cur_low3) / cl_vals[i - 1]
                cur_sid3 = None
                cur_high3 = -np.inf
                cur_low3 = np.inf
            continue
        if s != cur_sid3:
            if cur_sid3 is not None:
                last_val = (cur_high3 - cur_low3) / cl_vals[i - 1]
            cur_sid3 = s
            cur_high3 = hi_vals[i]
            cur_low3 = lo_vals[i]
        else:
            cur_high3 = max(cur_high3, hi_vals[i])
            cur_low3 = min(cur_low3, lo_vals[i])
    last_closed_range = pd.Series(vals, index=idx)

    out = pd.DataFrame(index=idx)
    out["atr24"] = atr24
    out["last_closed_session_range_rel"] = last_closed_range
    out["median_prev_sessions_range_rel"] = session_median_prev
    out["session_cum_ret"] = session_cum_ret
    out["is_session_hour"] = is_session_hour.astype(float)
    out["condA"] = (last_closed_range < session_median_prev).astype(float)
    return out


def generate_signals(df, n_sesiones, umbral_ret, hold_bars, stop_atr):
    ind = indicators(df, n_sesiones, umbral_ret, hold_bars, stop_atr)
    idx = df.index
    n = len(df)

    hours = idx.hour
    is_session_hour = (hours >= 8) & (hours <= 17)

    # detectar la ULTIMA barra de cada sesion europea: la barra de sesion cuya siguiente barra
    # ya no pertenece a la sesion (o es la ultima del dataset). Esto es causal: se conoce en el
    # momento en que llega la barra siguiente, pero la senal se marca en el cierre de esa barra
    # de hora_cierre en si misma (no depende de mirar la barra siguiente para SABER su valor,
    # solo para IDENTIFICAR cual fue la ultima; el disparo ocurre en su propio cierre).
    next_is_session = np.append(is_session_hour[1:], False)
    is_last_session_bar = is_session_hour & (~next_is_session)

    cond_a = ind["condA"].values.astype(bool)
    cum_ret = ind["session_cum_ret"].values
    valid_a = ~ind["median_prev_sessions_range_rel"].isna().values
    valid_ret = ~np.isnan(cum_ret)

    cond_b = valid_ret & (cum_ret < -umbral_ret)

    entries_raw = is_last_session_bar & cond_a & valid_a & cond_b

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    atr24 = ind["atr24"].values
    low_vals = df["low"].values
    close_vals = df["close"].values

    entry_indices = np.where(entries_raw)[0]

    in_position = False
    exit_target_idx = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position and entries_raw[i] and not np.isnan(atr24[i]):
            entries.iloc[i] = True
            in_position = True
            exit_target_idx = min(i + hold_bars, n - 1)
            stop_level = low_vals[i] - stop_atr * atr24[i]
            continue

        if in_position:
            if close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
            elif i >= exit_target_idx:
                exits.iloc[i] = True
                in_position = False

    return entries, exits