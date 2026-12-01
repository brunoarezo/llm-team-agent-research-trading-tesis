import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "umbral_debil": (0.3, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _monday_return(df):
    """Retorno de sesión del lunes, materializado solo tras el cierre completo
    del lunes. Se calcula por día natural (fecha), usando primer open y último
    close de cada lunes. Se propaga forward-only (sin datos futuros) mediante
    un mapa día->valor asignado a partir de la sesión siguiente."""
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # 0=lunes

    is_monday = dow == 0
    open_s = df["open"]
    close_s = df["close"]

    # Por cada día natural, primer open y último close (histórico, sin sesgo)
    grp = day[is_monday]
    first_open = open_s[is_monday].groupby(grp).transform("first")
    last_close = close_s[is_monday].groupby(grp).transform("first") * 0  # placeholder

    # Cálculo correcto: último close conocido hasta el momento dentro del lunes,
    # y el valor final del lunes es el último close de ese día natural.
    monday_close_by_day = close_s[is_monday].groupby(grp).transform("last")
    monday_open_by_day = open_s[is_monday].groupby(grp).transform("first")
    monday_ret_series = (monday_close_by_day / monday_open_by_day) - 1.0

    # Serie con el retorno final del lunes, indexada por día natural, pero solo
    # disponible desde la barra siguiente al cierre del lunes (shift(1) dentro del día
    # no es suficiente porque necesitamos el valor final del día completo).
    ret_by_day = monday_ret_series.groupby(grp).last()  # index: date del lunes

    return ret_by_day  # Series indexada por fecha (date) de cada lunes, con su retorno total


def _map_monday_ret_to_tuesday_entries(df, ret_by_monday):
    """Asigna a la primera barra de cada martes (o primer día hábil siguiente al
    lunes si el lunes fue festivo/sin barras) el retorno del lunes correspondiente,
    usando solo información ya cerrada (el lunes completo ya transcurrió)."""
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    result = pd.Series(np.nan, index=idx)

    # Para cada lunes con retorno calculado, buscar la primera barra de un día
    # posterior (misma semana, dow > 0) y asignarle el valor en su primera barra.
    unique_days = pd.Series(idx.date, index=idx).unique()
    unique_days = sorted(unique_days)

    monday_dates = sorted(ret_by_monday.index)

    for m_date in monday_dates:
        r = ret_by_monday.loc[m_date]
        # buscar el siguiente día natural con barras, posterior a m_date,
        # dentro de la misma semana ISO (evita saltar a la semana siguiente)
        m_week = pd.Timestamp(m_date).isocalendar()[:2]  # (year, week)
        candidates = [d for d in unique_days if d > m_date]
        target_day = None
        for d in candidates:
            d_week = pd.Timestamp(d).isocalendar()[:2]
            if d_week == m_week:
                target_day = d
                break
            elif d_week != m_week:
                break
        if target_day is None:
            continue
        mask_day = day == target_day
        if not mask_day.any():
            continue
        first_idx = idx[mask_day][0]
        result.loc[first_idx] = r

    return result


def indicators(df, n_vol, umbral_debil, hold_bars):
    close = df["close"]
    daily_ret = close.pct_change()
    vol = daily_ret.rolling(window=n_vol, min_periods=n_vol).std()

    ret_by_monday = _monday_return(df)
    monday_ret_at_tuesday = _map_monday_ret_to_tuesday_entries(df, ret_by_monday)

    # Forward-fill solo dentro del propio martes hacia adelante NO se hace:
    # la señal se activa únicamente en la barra donde el valor fue asignado
    # (primera barra del martes), por lo que no se propaga a barras futuras.
    umbral_normalizado = umbral_debil * vol

    out = pd.DataFrame(index=df.index)
    out["ret_lunes"] = monday_ret_at_tuesday
    out["vol_diaria"] = vol
    out["umbral_normalizado"] = umbral_normalizado
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, n_vol, umbral_debil, hold_bars):
    ind = indicators(df, n_vol, umbral_debil, hold_bars)

    ret_lunes = ind["ret_lunes"]
    umbral_normalizado = ind["umbral_normalizado"]

    condicion_entrada = (
        ret_lunes.notna()
        & umbral_normalizado.notna()
        & (ret_lunes < -umbral_normalizado)
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    day = pd.Series(idx.date, index=idx)

    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        entry_day = day.iloc[pos]
        # límite por hold_bars
        max_pos_by_hold = min(pos + hold_bars, n - 1)
        # límite por fin de la propia sesión (día natural) del martes
        same_day_mask = (day.values == entry_day)
        same_day_positions = np.where(same_day_mask)[0]
        last_pos_same_day = same_day_positions[-1] if len(same_day_positions) > 0 else pos

        # también se limita a no superar 2 sesiones (día de entrada + el siguiente)
        day_values = day.unique()
        day_order = list(pd.Series(day_values).sort_values())
        try:
            entry_day_idx = day_order.index(entry_day)
            max_day = day_order[min(entry_day_idx + 1, len(day_order) - 1)]
        except ValueError:
            max_day = entry_day
        two_session_mask = (day.values <= max_day)
        two_session_positions = np.where(two_session_mask)[0]
        last_pos_two_sessions = two_session_positions[-1] if len(two_session_positions) > 0 else pos

        exit_pos = min(max_pos_by_hold, last_pos_same_day, last_pos_two_sessions)
        exit_pos = max(exit_pos, pos)  # nunca antes de la propia entrada
        exits.iloc[exit_pos] = True

    return entries, exits