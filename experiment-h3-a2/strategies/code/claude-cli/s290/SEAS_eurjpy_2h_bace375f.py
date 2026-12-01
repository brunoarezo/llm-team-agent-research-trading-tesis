import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.3, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (6, 48, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _monday_return(df):
    """Retorno del lunes completo (primer close del lunes -> último close del lunes),
    asignado a cada barra en función del día de semana correspondiente, sin usar
    información futura: se calcula sobre lunes ya cerrados y se propaga (ffill)
    hacia adelante desde el cierre del lunes en curso."""
    dow = df.index.dayofweek  # lunes = 0
    close = df["close"]

    is_monday = pd.Series(dow == 0, index=df.index)

    # primer close del lunes de cada semana (usando la marca de semana ISO)
    week_id = df.index.to_series().dt.isocalendar().week.astype(int)
    year_id = df.index.to_series().dt.isocalendar().year.astype(int)
    week_key = year_id * 100 + week_id

    monday_close = close.where(is_monday)
    # primer close del lunes por semana
    first_monday_close = monday_close.groupby(week_key).transform("first")
    # último close del lunes "hasta el momento" dentro del propio lunes (expanding last, sin mirar futuro)
    monday_last_so_far = monday_close.groupby(week_key).cummax() * 0  # placeholder, no usar
    return first_monday_close, week_key, is_monday, close


def indicators(df, umbral_ret, n_vol, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = df.index.to_series().dt.dayofweek  # lunes = 0
    week_key = (
        df.index.to_series().dt.isocalendar().year.astype(int) * 100
        + df.index.to_series().dt.isocalendar().week.astype(int)
    )

    is_monday = dow == 0
    monday_close = close.where(is_monday)

    # primer close observado del lunes en cada semana (no usa futuro: es el primero cronológico)
    first_monday_close = monday_close.groupby(week_key).transform("first")

    # último close del lunes conocido HASTA la barra actual (propagación causal dentro del lunes)
    monday_close_ffill = monday_close.groupby(week_key).ffill()

    # retorno acumulado del lunes hasta la última barra de lunes observada, calculado punto a punto
    monday_return_running = (monday_close_ffill / first_monday_close) - 1.0

    # el retorno "del lunes completo" queda fijo (congelado) en la última barra del lunes
    # y se propaga hacia el resto de la semana usando solo información ya conocida (ffill),
    # nunca mirando hacia adelante.
    monday_full_return = monday_return_running.where(is_monday).groupby(week_key).ffill()
    monday_full_return = monday_full_return.groupby(week_key).ffill()

    # desviación típica de los retornos diarios (close a close, barra a barra) de las últimas n_vol sesiones
    daily_ret = close.pct_change()
    vol = daily_ret.rolling(n_vol, min_periods=n_vol).std()
    vol = vol.shift(1)  # solo información hasta la barra anterior

    # ATR(14) de 2h, causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["monday_full_return"] = monday_full_return
    out["vol_daily"] = vol
    out["dow"] = dow
    out["atr14"] = atr14
    out["week_key"] = week_key
    return out


def generate_signals(df, umbral_ret, n_vol, hold_bars, stop_atr):
    ind = indicators(df, umbral_ret, n_vol, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]
    n = len(df)

    dow = ind["dow"].to_numpy()
    monday_full_return = ind["monday_full_return"].to_numpy()
    vol_daily = ind["vol_daily"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    week_key = ind["week_key"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # condición: barra de martes (dow == 1), lunes anterior con retorno negativo
    # y magnitud superior a umbral_ret * desviación típica de retornos diarios
    is_tuesday = dow == 1
    monday_neg_strong = (monday_full_return < 0) & (
        np.abs(monday_full_return) > (umbral_ret * vol_daily)
    )

    # solo la primera barra cerrada del martes de cada semana
    first_tuesday_of_week = np.zeros(n, dtype=bool)
    seen_weeks = set()
    for i in range(n):
        if is_tuesday[i]:
            wk = week_key[i]
            if wk not in seen_weeks:
                first_tuesday_of_week[i] = True
                seen_weeks.add(wk)

    valid = (
        first_tuesday_of_week
        & monday_neg_strong
        & ~np.isnan(vol_daily)
        & ~np.isnan(monday_full_return)
        & ~np.isnan(atr14)
    )

    entries[valid] = True

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if entries[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                stop_price = entry_price - stop_atr * atr14[i]
                # no se puede salir en la propia barra de entrada
        else:
            bars_held = i - entry_idx
            hit_stop = low_arr[i] < stop_price
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1

    # evitar entrar de nuevo mientras ya se está en posición
    entries = entries & ~(pd.Series(exits, index=df.index).shift(1).fillna(False).to_numpy() == False) if False else entries

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    # anular entradas que caen mientras ya hay una posición abierta
    pos = False
    final_entries = np.zeros(n, dtype=bool)
    for i in range(n):
        if pos:
            final_entries[i] = False
            if exits[i]:
                pos = False
        else:
            if entries[i]:
                final_entries[i] = True
                pos = True
            if exits[i]:
                pos = False

    entries_s = pd.Series(final_entries, index=df.index)

    return entries_s, exits_s