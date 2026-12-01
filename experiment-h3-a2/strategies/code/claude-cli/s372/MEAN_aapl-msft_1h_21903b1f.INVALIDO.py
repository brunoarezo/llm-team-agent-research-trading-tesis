import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_gap": (0.2, 1.5, "float"),
    "gap_max": (1.5, 4.0, "float"),
    "n_dias": (10, 60, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _daily_atr14(df):
    # ATR(14) calculado sobre barras diarias reconstruidas a partir del 1h,
    # usando solo información ya cerrada (sin mirar el futuro).
    day = _session_date(df.index)
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=5).mean()
    return atr  # indexado por fecha (date)


def _first_bar_mask(df):
    day = _session_date(df.index)
    return ~day.duplicated(keep="first")


def _last_bar_mask(df):
    day = _session_date(df.index)
    return ~day.duplicated(keep="last")


def _bar_index_in_session(df):
    day = _session_date(df.index)
    return day.groupby(day).cumcount()


def _build_frame(df, n_dias):
    day = _session_date(df.index)
    is_first = _first_bar_mask(df)
    bar_pos = _bar_index_in_session(df)

    # close de la última barra de la sesión anterior, propagado hacia adelante
    # y disponible desde el inicio del día siguiente (sin usar futuro).
    daily_close = df["close"].groupby(day).last()
    prev_session_close_by_day = daily_close.shift(1)
    prev_session_close = day.map(prev_session_close_by_day)

    # open de la primera barra de hoy, propagado dentro del día
    daily_open = df["open"].groupby(day).first()
    today_open_by_day = daily_open
    today_open = day.map(today_open_by_day)

    gap = today_open - prev_session_close
    atr_d = _daily_atr14(df)
    atr_today = day.map(atr_d)
    # desviacion tipica de los gaps de las ultimas n_dias sesiones (solo pasado)
    gap_by_day = (daily_open - daily_close.shift(1)).rename("gap_daily")
    gap_std = gap_by_day.rolling(n_dias, min_periods=5).std().shift(1)
    gap_std_today = day.map(gap_std)

    norm_base = atr_today.where(atr_today.notna() & (atr_today > 0), gap_std_today)
    norm_gap = gap / norm_base

    # datos de la primera barra de la sesion (open/high/low/close), propagados
    first_open = df["open"].where(is_first).groupby(day).first()
    first_high = df["high"].where(is_first).groupby(day).first()
    first_low = df["low"].where(is_first).groupby(day).first()
    first_close = df["close"].where(is_first).groupby(day).first()

    first_open_today = day.map(first_open)
    first_high_today = day.map(first_high)
    first_low_today = day.map(first_low)
    first_close_today = day.map(first_close)

    rng = (first_high_today - first_low_today)
    lower_third = first_low_today + rng / 3.0
    absorption_ok = (first_close_today > first_open_today) | (first_close_today > lower_third)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["norm_gap"] = norm_gap
    out["atr_daily"] = atr_today
    out["gap_std"] = gap_std_today
    out["prev_session_close"] = prev_session_close
    out["today_open"] = today_open
    out["first_close"] = first_close_today
    out["absorption_ok"] = absorption_ok
    out["bar_pos"] = bar_pos
    out["is_second_bar"] = bar_pos == 1
    out["day"] = day
    return out


def indicators(df_a, df_b, umbral_gap, gap_max, n_dias, hold_bars, stop_atr):
    ind_a = _build_frame(df_a, n_dias)
    ind_b = _build_frame(df_b, n_dias)

    out = pd.DataFrame(index=df_a.index)
    out["norm_gap_a"] = ind_a["norm_gap"]
    out["norm_gap_b"] = ind_b["norm_gap"]
    out["gap_a"] = ind_a["gap"]
    out["gap_b"] = ind_b["gap"]
    out["atr_daily_a"] = ind_a["atr_daily"]
    out["atr_daily_b"] = ind_b["atr_daily"]
    out["absorption_ok_a"] = ind_a["absorption_ok"]
    out["absorption_ok_b"] = ind_b["absorption_ok"]
    out["prev_session_close_a"] = ind_a["prev_session_close"]
    out["prev_session_close_b"] = ind_b["prev_session_close"]
    out["is_second_bar"] = ind_a["is_second_bar"]
    out["bar_pos"] = ind_a["bar_pos"]
    out["hold_bars"] = hold_bars
    out["stop_atr"] = stop_atr
    out["umbral_gap"] = umbral_gap
    out["gap_max"] = gap_max
    return out


def generate_signals(df_a, df_b, umbral_gap, gap_max, n_dias, hold_bars, stop_atr):
    ind_a = _build_frame(df_a, n_dias)
    ind_b = _build_frame(df_b, n_dias)

    is_second = ind_a["is_second_bar"].reindex(df_a.index).fillna(False)
    is_last = _last_bar_mask(df_a).reindex(df_a.index).fillna(False)

    def entry_condition(ind):
        neg_gap = ind["gap"] < 0
        magnitude_ok = ind["norm_gap"].abs() >= umbral_gap
        not_too_extreme = ind["norm_gap"].abs() < gap_max
        absorption_ok = ind["absorption_ok"]
        return (
            neg_gap.fillna(False)
            & magnitude_ok.fillna(False)
            & not_too_extreme.fillna(False)
            & absorption_ok.fillna(False)
        )

    cond_a = entry_condition(ind_a)
    cond_b = entry_condition(ind_b)

    # Entrada en largo del spread: ambas patas muestran la condicion de
    # reversion de gap en su segunda barra de sesion (flujo de cartera
    # correlacionado entre aapl y msft).
    entry_signal = (cond_a & cond_b & is_second).fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)  # estrategia solo-largo del spread
    salidas_corto = pd.Series(False, index=df_a.index)

    close_a = df_a["close"]
    atr_a_by_bar = ind_a["atr_daily"].reindex(df_a.index)
    prev_close_a = ind_a["prev_session_close"].reindex(df_a.index)
    day_a = ind_a["day"].reindex(df_a.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_day = None
    entry_atr = np.nan
    bars_values = entry_signal.values
    idx_list = df_a.index

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price = close_a.iloc[i]
            cur_day = day_a.iloc[i]
            reached_prev_close = (not pd.isna(prev_close_a.iloc[entry_idx])) and (
                price >= prev_close_a.iloc[entry_idx]
            )
            stop_hit = (not pd.isna(entry_atr)) and entry_atr > 0 and (
                (entry_price - price) >= stop_atr * entry_atr
            )
            forced_close = cur_day != entry_day or (
                cur_day == entry_day and is_last.iloc[i]
            )
            if (
                bars_held >= hold_bars
                or reached_prev_close
                or stop_hit
                or forced_close
            ):
                salidas_largo.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if bars_values[i] and not is_last.iloc[i]:
            entradas_largo.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_a.iloc[i]
            entry_day = day_a.iloc[i]
            entry_atr = atr_a_by_bar.iloc[i]

    if in_position:
        salidas_largo.iloc[n - 1] = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto