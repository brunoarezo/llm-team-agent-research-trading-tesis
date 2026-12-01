import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_fix": (2, 8, "int"),          # nº de barras de 15min que forman la ventana de fixing (30min-2h)
    "d_in": (0.5, 3.0, "float"),     # umbral del desplazamiento normalizado para entrar en largo
    "hold_bars": (2, 16, "int"),     # barras de 15min que se mantiene la posición (30min-4h)
    "stop_atr": (0.5, 3.0, "float"), # múltiplo de ATR para el stop de protección
    "n_hist": (10, 60, "int"),       # nº de días previos usados para la normalización estacional
}

# Constantes fijas del diseño (no son parámetros libres a optimizar):
_HORA_FIX = 16   # hora de cierre de la ventana de cobertura de la tarde de Londres, en el huso del índice
_ATR_N = 14      # periodo del ATR usado para el stop


def _minute_of_day(index):
    return index.hour * 60 + index.minute


def _daily_displacement(df, w_fix):
    """
    Calcula, para cada día, el desplazamiento log-retorno de la ventana de
    fixing de esa tarde, usando exclusivamente barras cerradas de ese mismo
    día. También devuelve la máscara de la barra de entrada (primera barra
    tras el cierre de la ventana) y el día calendario de cada barra.
    """
    minute = _minute_of_day(df.index)
    fix_end_min = _HORA_FIX * 60
    window_start_min = fix_end_min - w_fix * 15
    baseline_min = window_start_min - 15

    close = df["close"]
    dates = df.index.normalize()

    entry_mask = (minute == fix_end_min)
    last_window_mask = (minute == (fix_end_min - 15))
    baseline_mask = (minute == baseline_min)

    # Como mucho una barra por día cumple cada máscara: max() ignora los NaN
    # del resto de barras y deja el único valor válido de ese día.
    last_window_close = close.where(last_window_mask).groupby(dates).max()
    baseline_close = close.where(baseline_mask).groupby(dates).max()

    desplaz_by_day = np.log(last_window_close) - np.log(baseline_close)
    return desplaz_by_day, entry_mask, dates


def indicators(df, w_fix, d_in, hold_bars, stop_atr, n_hist):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    desplaz_by_day, entry_mask, dates = _daily_displacement(df, w_fix)

    # Normalización estacional: desviación típica del desplazamiento de esa
    # misma franja horaria en los n_hist días anteriores (se excluye el día
    # actual con shift(1) para no usar información del propio día).
    std_hist_by_day = desplaz_by_day.rolling(
        n_hist, min_periods=max(5, n_hist // 3)
    ).std()
    std_hist_by_day = std_hist_by_day.shift(1)
    std_hist_by_day = std_hist_by_day.replace(0.0, np.nan)

    desplaz_norm_by_day = desplaz_by_day / std_hist_by_day

    # El valor diario solo se conoce al cerrar la ventana de fixing: se
    # coloca únicamente sobre la barra de entrada correspondiente a ese día.
    desplaz_series = pd.Series(np.nan, index=df.index)
    desplaz_norm_series = pd.Series(np.nan, index=df.index)

    dias_en_entrada = dates[entry_mask]
    desplaz_series.loc[entry_mask] = dias_en_entrada.map(desplaz_by_day).to_numpy()
    desplaz_norm_series.loc[entry_mask] = dias_en_entrada.map(desplaz_norm_by_day).to_numpy()

    # ATR causal (periodo fijo) para la gestión del stop de protección.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["desplaz"] = desplaz_series
    out["desplaz_norm"] = desplaz_norm_series
    out["atr"] = atr
    out["is_entry_bar"] = entry_mask
    return out


def generate_signals(df, w_fix, d_in, hold_bars, stop_atr, n_hist):
    ind = indicators(df, w_fix, d_in, hold_bars, stop_atr, n_hist)
    close = df["close"]

    # Condición de entrada: barra de entrada del día y desplazamiento
    # anómalamente negativo para esa hora (flujo forzado que empujó el euro
    # a la baja) -> se compra esperando la reversión.
    raw_entry = ind["is_entry_bar"] & (ind["desplaz_norm"] < -d_in)

    n = len(df)
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
        else:
            if raw_entry_arr[i] and not np.isnan(atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits