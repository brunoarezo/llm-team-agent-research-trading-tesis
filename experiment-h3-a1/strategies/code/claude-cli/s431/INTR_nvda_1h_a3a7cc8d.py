import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "bars_before_close": (1, 4, "int"),
    "move_mult": (0.3, 2.5, "float"),
    "atr_len": (5, 30, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, bars_before_close, move_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dates = _session_date(df.index)

    # Posición de barra dentro de la sesión (0 = primera barra del día)
    bar_in_session = dates.groupby(dates).cumcount() if False else None
    # groupby.cumcount necesita objeto groupby real:
    grp = dates.groupby(dates)
    bar_in_session = df.groupby(dates).cumcount()

    # número de barras totales observadas hasta ahora en el día (para contar
    # desde el final sin mirar al futuro, usamos el conteo final del día
    # solapado con un cálculo causal: la barra "n antes del cierre" se
    # determina por hora de reloj fija más abajo).

    # Primera barra de cada sesión (open de referencia para retorno intradía)
    first_close_of_day = close.groupby(dates).transform("first")
    intraday_return = (close - first_close_of_day) / first_close_of_day

    # ATR diario aproximado a partir de rango de barras de 1h ya cerradas,
    # agregado por día, usando solo barras pasadas (sin mirar al futuro).
    daily_range = (high - low)
    # Rango diario acumulado causal: max-min de high/low del día hasta la barra actual
    day_high_cum = high.groupby(dates).cummax()
    day_low_cum = low.groupby(dates).cummin()
    approx_daily_range_cum = day_high_cum - day_low_cum

    # Serie de "rango diario final" por día (resample diario con las barras
    # de 1h ya cerradas de días PASADOS, nunca del día en curso) para
    # construir el ATR causal.
    daily_high = df["high"].resample("1D").max()
    daily_low = df["low"].resample("1D").min()
    daily_true_range = (daily_high - daily_low).dropna()
    atr_daily = daily_true_range.rolling(atr_len, min_periods=atr_len).mean()
    # Desplazamos el ATR diario un día para que solo use información de días
    # ya cerrados (causal, sin shift negativo).
    atr_daily_shifted = atr_daily.shift(1)
    # Reindexamos a la frecuencia intradía mediante forward-fill (el valor de
    # ATR de un día está disponible desde el inicio de la sesión siguiente).
    atr_on_bars = atr_daily_shifted.reindex(df.index, method="ffill")

    # Hora de reloj de cada barra
    bar_time = df.index.time

    # Para detectar "bars_before_close barras antes del final de la sesión"
    # usando reloj fijo (no inspección de barras futuras), calculamos para
    # cada día la hora de cierre regular como la última hora de reloj
    # observada HISTÓRICAMENTE (usamos el horario estándar de mercado:
    # última barra de 1h de la sesión regular). Para evitar mirar al futuro
    # dentro del propio día, usamos el conjunto de horas de barra típicas
    # del instrumento (asumimos sesión regular estándar us equities:
    # barras horarias que terminan a las 16:00 hora de mercado, dado que el
    # índice del dataframe ya viene en hora de mercado/reloj fijo).
    unique_times = sorted(set(bar_time))
    # Mapeamos cada hora de barra a su posición dentro de la rejilla horaria
    # típica (0 = primera hora del día, N-1 = última hora del día), fija de
    # antemano por el reloj, no por inspección de barras futuras del día en
    # curso.
    time_to_idx = {t: i for i, t in enumerate(unique_times)}
    n_times = len(unique_times)
    bar_time_idx = np.array([time_to_idx[t] for t in bar_time])
    # barras restantes hasta el cierre según la rejilla horaria fija
    bars_to_close = (n_times - 1) - bar_time_idx
    bars_to_close = pd.Series(bars_to_close, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["intraday_return"] = intraday_return
    out["atr_on_bars"] = atr_on_bars
    out["threshold"] = move_mult * atr_on_bars / first_close_of_day
    out["bars_to_close"] = bars_to_close
    out["bar_in_session"] = bar_in_session
    out["is_entry_bar"] = (bars_to_close == bars_before_close).astype(int)
    out["is_last_bar"] = (bars_to_close == 0).astype(int)
    return out


def generate_signals(df, bars_before_close, move_mult, atr_len):
    ind = indicators(df, bars_before_close, move_mult, atr_len)

    intraday_return = ind["intraday_return"]
    threshold = ind["threshold"]
    is_entry_bar = ind["is_entry_bar"].astype(bool)
    is_last_bar = ind["is_last_bar"].astype(bool)

    condition_move = intraday_return > threshold
    entries = is_entry_bar & condition_move

    dates = _session_date(df.index)

    # Salida: en la última barra de la sesión, o antes si el retorno
    # intradía se gira a negativo tras haber entrado.
    exits = is_last_bar.copy()

    # Marcamos también la reversión a negativo como salida anticipada,
    # evaluada barra a barra de forma causal (sin mirar al futuro).
    reversal_exit = intraday_return < 0

    exits = exits | reversal_exit

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits