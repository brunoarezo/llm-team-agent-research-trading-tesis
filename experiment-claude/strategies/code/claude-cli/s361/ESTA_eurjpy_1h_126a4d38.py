import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (7, 10, "int"),
    "m": (0.3, 3.0, "float"),
    "n": (5, 30, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_entrada, m, n, hold_bars):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    idx = df.index

    day = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Apertura del día (causal: siempre se refiere a la barra más temprana del día,
    # que ya ocurrió en o antes de la barra actual).
    first_open = open_.groupby(day).transform("first")

    # Retorno acumulado desde la apertura del día hasta la barra actual (causal).
    asian_cum_ret = close / first_open - 1.0

    # Mínimo acumulado (expanding) desde la apertura del día hasta la barra actual (causal).
    asian_cum_min = low.groupby(day).cummin()

    # Media móvil causal de n barras (usa solo la barra actual y pasadas).
    asian_sma = close.rolling(window=int(n), min_periods=int(n)).mean()

    # Retorno del bloque asiático "cerrado": el que se observa en la última barra
    # asiática (hora_entrada - 1). Se construye una serie diaria con ese valor.
    last_asian_hour = (int(hora_entrada) - 1) % 24
    is_last_asian_bar = hour == last_asian_hour
    daily_ret_marked = asian_cum_ret.where(is_last_asian_bar)
    daily_series = daily_ret_marked.groupby(day).first()

    # Desviación típica del retorno del bloque asiático en las n sesiones PREVIAS
    # (shift(1) a nivel diario excluye el día en curso -> sin fuga de información).
    daily_std = daily_series.shift(1).rolling(window=int(n), min_periods=int(n)).std()
    asian_ret_std = day.map(daily_std)

    close_vs_asian_sma = close - asian_sma

    out = pd.DataFrame(
        {
            "asian_cum_ret": asian_cum_ret,
            "asian_cum_min": asian_cum_min,
            "asian_sma": asian_sma,
            "asian_ret_std": asian_ret_std,
            "close_vs_asian_sma": close_vs_asian_sma,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, m, n, hold_bars):
    ind = indicators(df, hora_entrada, m, n, hold_bars)
    idx = df.index
    close = df["close"]

    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    # Todo lo que se usa en la decisión de entrada proviene de la barra anterior
    # (la última barra asiática ya cerrada), nunca de la barra actual o futuras.
    asian_ret_prev = ind["asian_cum_ret"].shift(1)
    asian_min_prev = ind["asian_cum_min"].shift(1)
    asian_sma_prev = ind["asian_sma"].shift(1)
    close_prev = close.shift(1)
    std_prev = ind["asian_ret_std"]  # ya construida solo con sesiones pasadas

    is_entry_hour = hour == int(hora_entrada)
    is_midweek = dow.isin([1, 2, 3])  # martes, miércoles, jueves
    cond_weak = asian_ret_prev < (-float(m) * std_prev)
    cond_below_sma = close_prev < asian_sma_prev

    entry_candidate = is_entry_hour & is_midweek & cond_weak & cond_below_sma
    entry_candidate = entry_candidate.fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_candidate_vals = entry_candidate.to_numpy()
    close_vals = close.to_numpy()
    asian_min_prev_vals = asian_min_prev.to_numpy()

    in_position = False
    bars_in_trade = 0
    invalidation_level = np.nan
    hold_bars_int = int(hold_bars)

    entries_vals = entries.to_numpy().copy()
    exits_vals = exits.to_numpy().copy()

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            price_invalid = (not np.isnan(invalidation_level)) and (
                close_vals[i] < invalidation_level
            )
            time_exit = bars_in_trade >= hold_bars_int
            if price_invalid or time_exit:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
                invalidation_level = np.nan
        else:
            if entry_candidate_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_trade = 0
                invalidation_level = asian_min_prev_vals[i]

    entries = pd.Series(entries_vals, index=idx)
    exits = pd.Series(exits_vals, index=idx)

    return entries, exits