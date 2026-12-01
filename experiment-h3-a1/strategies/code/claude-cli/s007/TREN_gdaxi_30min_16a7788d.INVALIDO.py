import pandas as pd
import numpy as np

PARAM_SPACE = {
    "formation_bars": (2, 8, "int"),
    "atr_len": (10, 40, "int"),
    "k_atr": (0.2, 2.0, "float"),
    "upper_third": (0.5, 0.9, "float"),
}


def _session_id(index):
    # Un id de sesión por día (fecha calendario)
    return index.normalize()


def _session_mask(index):
    minutes = index.hour * 60 + index.minute
    start = 7 * 60
    end = 15 * 60 + 30
    return (minutes >= start) & (minutes <= end)


def indicators(df, formation_bars, atr_len, k_atr, upper_third):
    idx = df.index
    in_session = _session_mask(idx)
    session_id = _session_id(idx)

    n = len(df)
    open_arr = df["open"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    session_arr = in_session.to_numpy()
    sess_id_arr = session_id.to_numpy()

    # True range para ATR diario (calculado sobre TODAS las barras de 30min,
    # usando solo barras anteriores al inicio de la sesión de hoy)
    prev_close = df["close"].shift(1).to_numpy()
    tr = np.maximum(
        high_arr - low_arr,
        np.maximum(
            np.abs(high_arr - prev_close),
            np.abs(low_arr - prev_close),
        ),
    )
    tr_series = pd.Series(tr, index=idx)
    # ATR simple sobre atr_len barras previas (rolling shift(1) evita usar la barra actual)
    atr_roll = tr_series.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    O = np.full(n, np.nan)
    C1 = np.full(n, np.nan)
    session_high_form = np.full(n, np.nan)
    session_low_form = np.full(n, np.nan)
    atr_at_open = np.full(n, np.nan)
    bar_count_in_session = np.zeros(n, dtype=int)

    # Recorremos por sesión (día) para construir agregados solo con barras
    # ya cerradas de la propia sesión, sin usar la barra activa.
    cur_session = None
    session_open = np.nan
    session_open_idx = -1
    session_atr = np.nan
    count = 0
    form_highs = []
    form_lows = []
    c1_val = np.nan

    for i in range(n):
        if not session_arr[i]:
            cur_session = None
            continue
        sid = sess_id_arr[i]
        if sid != cur_session:
            # nueva sesión: reiniciar acumuladores
            cur_session = sid
            session_open = open_arr[i]
            session_open_idx = i
            # ATR calculado con barras estrictamente anteriores al inicio de sesión
            session_atr = atr_roll[idx[i]] if idx[i] in atr_roll.index else np.nan
            count = 0
            form_highs = []
            form_lows = []
            c1_val = np.nan

        count += 1
        bar_count_in_session[i] = count

        # Acumular rango de formación solo mientras estamos dentro de las
        # primeras formation_bars barras de la sesión (barras ya cerradas)
        if count <= formation_bars:
            form_highs.append(high_arr[i])
            form_lows.append(low_arr[i])
            if count == formation_bars:
                c1_val = close_arr[i]

        O[i] = session_open
        atr_at_open[i] = session_atr
        if len(form_highs) > 0:
            session_high_form[i] = max(form_highs)
            session_low_form[i] = min(form_lows)
        C1[i] = c1_val

    r = (C1 - O) / O
    atr_frac = k_atr * atr_at_open / O
    range_form = session_high_form - session_low_form
    # posición de C1 dentro del rango de formación (0 = low, 1 = high)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_in_range = np.where(
            range_form > 0, (C1 - session_low_form) / range_form, np.nan
        )

    out = pd.DataFrame(
        {
            "session_open": O,
            "c1_close": C1,
            "r_move": r,
            "atr_threshold_frac": atr_frac,
            "session_high_form": session_high_form,
            "session_low_form": session_low_form,
            "pos_in_range": pos_in_range,
            "bar_count_in_session": bar_count_in_session,
            "atr_at_open": atr_at_open,
        },
        index=idx,
    )
    return out


def generate_signals(df, formation_bars, atr_len, k_atr, upper_third):
    idx = df.index
    ind = indicators(df, formation_bars, atr_len, k_atr, upper_third)
    in_session = _session_mask(idx)
    session_id = _session_id(idx)

    n = len(df)
    close_arr = df["close"].to_numpy()
    bar_count = ind["bar_count_in_session"].to_numpy()
    r = ind["r_move"].to_numpy()
    atr_thr = ind["atr_threshold_frac"].to_numpy()
    pos_in_range = ind["pos_in_range"].to_numpy()
    low_form = ind["session_low_form"].to_numpy()
    session_arr = in_session.to_numpy()
    sess_id_arr = session_id.to_numpy()

    # La condición de disparo se evalúa en la barra número formation_bars
    # (C1 ya cerrada); la entrada real ocurre en la SIGUIENTE barra (open),
    # lo que representamos marcando entries=True en la barra siguiente.
    trigger = (
        session_arr
        & (bar_count == formation_bars)
        & (r > atr_thr)
        & (pos_in_range >= upper_third)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_session = None
    stop_level = np.nan

    for i in range(n):
        # Señal de entrada: se generó el disparo en la barra anterior (i-1)
        if i > 0 and trigger[i - 1] and not in_position and session_arr[i]:
            entries[i] = True
            in_position = True
            entry_session = sess_id_arr[i]
            stop_level = low_form[i]

        if in_position:
            is_last_bar_of_session = (
                session_arr[i]
                and (i == n - 1 or sess_id_arr[i + 1] != entry_session or not session_arr[i + 1])
            )
            # Invalidación: close por debajo del mínimo de formación
            invalidated = (
                sess_id_arr[i] == entry_session
                and not np.isnan(stop_level)
                and close_arr[i] < stop_level
            )
            # Nunca salir en la misma barra de entrada
            if i > 0 and trigger[i - 1] and sess_id_arr[i] == entry_session and entries[i]:
                pass
            else:
                if invalidated or is_last_bar_of_session or sess_id_arr[i] != entry_session:
                    exits[i] = True
                    in_position = False
                    entry_session = None
                    stop_level = np.nan

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits