import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_finales": (1, 4, "int"),
    "dias_debilidad": (1, 4, "int"),
    "ventana_ma": (5, 50, "int"),
    "hold_bars": (1, 6, "int"),
}


def _daily_closes(df):
    # Cierre de cada sesión diaria completa, indexado por fecha (día).
    return df["close"].groupby(df.index.normalize()).last()


def indicators(df, barras_finales, dias_debilidad, ventana_ma, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # viernes = 4

    is_friday = pd.Series(dow == 4, index=idx)

    # Posición (0-based) de la barra dentro de su día, calculada solo con
    # barras hasta la actual (no mira el futuro del propio día).
    day_key = idx.normalize()
    day_key_series = pd.Series(day_key, index=idx)
    bar_pos_in_day = day_key_series.groupby(day_key_series).cumcount()

    # Conteo total de barras que YA han ocurrido del día hasta ahora (incluyente).
    bars_so_far = bar_pos_in_day + 1

    # Cierres diarios completos (de días anteriores al actual).
    daily_close = _daily_closes(df)
    daily_close_shifted = daily_close.shift(1)  # último cierre diario ya cerrado
    # retorno acumulado de las dias_debilidad sesiones completas previas
    daily_ret_n = daily_close_shifted.pct_change(dias_debilidad - 1) if dias_debilidad > 1 else None
    if dias_debilidad == 1:
        weakness_ret_daily = daily_close_shifted.pct_change(1)
    else:
        weakness_ret_daily = daily_close_shifted / daily_close_shifted.shift(dias_debilidad - 1) - 1

    # Mapear el valor diario (basado en días ya cerrados) a cada barra intradía
    # usando el día de la barra; como usamos shift(1) sobre daily_close, nunca
    # incluye el día en curso.
    weakness_ret = day_key_series.map(weakness_ret_daily)

    ma = df["close"].rolling(ventana_ma, min_periods=ventana_ma).mean()
    rolling_max_prev = df["close"].rolling(ventana_ma, min_periods=ventana_ma).max().shift(1)

    out = pd.DataFrame(index=idx)
    out["is_friday"] = is_friday.astype(float)
    out["bar_pos_in_day"] = bar_pos_in_day.astype(float)
    out["bars_so_far"] = bars_so_far.astype(float)
    out["weakness_ret"] = weakness_ret
    out["ma"] = ma
    out["rolling_max_prev"] = rolling_max_prev
    out["close"] = df["close"]
    return out


def generate_signals(df, barras_finales, dias_debilidad, ventana_ma, hold_bars):
    ind = indicators(df, barras_finales, dias_debilidad, ventana_ma, hold_bars)
    idx = df.index
    n = len(df)

    day_key = idx.normalize()
    day_key_series = pd.Series(day_key, index=idx)

    # Conteo total de barras del día, pero SOLO conocido retrospectivamente
    # (no se puede saber cuántas barras tendrá el día de antemano sin mirar
    # el futuro). Para evitar look-ahead, usamos un criterio basado
    # exclusivamente en la HORA de la barra: consideramos "últimas
    # barras_finales del día" a aquellas cuya hora está entre las últimas
    # horas típicas de la sesión. Como alternativa robusta y causal,
    # usamos la posición dentro del día tal como se conoce al momento de
    # la barra: evaluamos simplemente si faltan pocas barras para el cierre
    # de la semana usando la hora del día (hour) respecto al cierre del
    # mercado, infiriendo el número de barras finales por la hora máxima
    # observada HISTÓRICAMENTE hasta esa fecha (nunca del día en curso ni
    # de días futuros).

    hour = pd.Series(idx.hour, index=idx)
    # Hora máxima de barra observada por día, pero el día en curso avanza
    # por filas: usamos un "expanding max" por día que en el momento t solo
    # conoce las horas ya vistas ese mismo día hasta t (causal dentro del día).
    hour_running_max_in_day = hour.groupby(day_key_series).cummax()

    # Hora de cierre "típica" del día, estimada de forma causal como el
    # máximo histórico de horas vistas en días de viernes anteriores
    # (shift para no usar el día actual), con fallback al running max de hoy.
    friday_mask_hist = day_key_series.dt.dayofweek == 4
    last_hour_per_day = hour.groupby(day_key_series).max()
    last_hour_per_day_shifted_by_day = last_hour_per_day.shift(1)
    typical_last_hour_known = pd.Series(
        last_hour_per_day_shifted_by_day.reindex(day_key_series).values,
        index=idx,
    )
    # Umbral causal: usamos el running max de horas vistas hoy como proxy
    # de "hora final conocida hasta el momento" (nunca mira adelante).
    effective_last_hour = hour_running_max_in_day.combine(
        typical_last_hour_known.fillna(hour_running_max_in_day), max
    )

    # Barras finales del día: aquellas cuya hora está dentro de las
    # `barras_finales` horas más cercanas a effective_last_hour, usando
    # solo información ya observada (hour <= effective_last_hour por
    # construcción, y effective_last_hour no usa el futuro).
    bars_per_day_typical = (24 // 2)  # timeframe 2h aproximado, solo referencial
    is_near_close = (effective_last_hour - hour) < (barras_finales * 2)

    is_friday = ind["is_friday"].astype(bool)
    weakness = ind["weakness_ret"] < 0
    below_ma = ind["close"] < ind["ma"]

    entries_raw = is_friday & is_near_close & weakness & below_ma
    entries_raw = entries_raw.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position and bool(entries_raw.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            continue
        if in_position:
            bars_held = i - entry_i
            target_hit = False
            rmax = ind["rolling_max_prev"].iloc[i]
            if pd.notna(rmax) and df["close"].iloc[i] > rmax:
                target_hit = True
            if bars_held >= hold_bars or target_hit:
                exits.iloc[i] = True
                in_position = False

    return entries, exits