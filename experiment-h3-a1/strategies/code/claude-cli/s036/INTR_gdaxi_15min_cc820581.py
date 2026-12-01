import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "r": (2, 10, "int"),           # nº de barras de 15min tras la apertura donde se busca el extremo
    "g": (0.15, 1.5, "float"),     # hueco mínimo exigido, en múltiplos del ATR diario
    "s": (0.3, 2.5, "float"),      # stop, en múltiplos del ATR diario, bajo el mínimo de entrada
    "atr_period": (5, 30, "int"),  # nº de sesiones diarias completas usadas para el ATR
}

# Horario fijo de la sesión de Xetra (constante de mercado, no un parámetro libre).
_SESSION_CLOSE_TIME = pd.Timestamp("17:15").time()  # última barra de 15min antes del cierre (17:30)


def _daily_atr_and_prevclose(df, atr_period):
    dates = df.index.normalize()
    daily_high = df["high"].groupby(dates).max()
    daily_low = df["low"].groupby(dates).min()
    daily_close = df["close"].groupby(dates).last()
    daily_prev_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - daily_prev_close).abs(),
            (daily_low - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # Solo se puede usar el ATR de días YA CERRADOS: se desplaza un día completo.
    atr_usable = atr.shift(1)
    prev_close_usable = daily_close.shift(1)
    return atr_usable, prev_close_usable, dates


def indicators(df, r, g, s, atr_period):
    atr_by_day, prevclose_by_day, dates = _daily_atr_and_prevclose(df, atr_period)
    dates_series = pd.Series(dates, index=df.index)

    atr_daily = dates_series.map(atr_by_day).astype(float)
    prev_day_close = dates_series.map(prevclose_by_day).astype(float)

    bars_since_open = df.groupby(dates).cumcount()

    # Mínimo del día conocido hasta la barra ANTERIOR (causal, no incluye la barra actual).
    running_min_low = df["low"].groupby(dates).cummin()
    prior_day_min_low = running_min_low.groupby(dates).shift(1)

    gap_ratio = (prev_day_close - df["low"]) / atr_daily.replace(0, np.nan)

    within_window = bars_since_open < r
    is_new_day_low = df["low"] < prior_day_min_low.fillna(np.inf)
    extreme_flag = (within_window & is_new_day_low & (gap_ratio > g)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bars_since_open"] = bars_since_open.astype(float)
    out["prev_day_close"] = prev_day_close
    out["atr_daily"] = atr_daily
    out["prior_day_min_low"] = prior_day_min_low
    out["gap_ratio"] = gap_ratio
    out["extreme_flag"] = extreme_flag
    out["stop_distance"] = s * atr_daily
    return out


def generate_signals(df, r, g, s, atr_period):
    ind = indicators(df, r, g, s, atr_period)
    dates = df.index.normalize()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    high = df["high"].values
    close = df["close"].values
    times = df.index.time
    day_codes = dates.values

    extreme_flag = ind["extreme_flag"].values
    prev_day_close = ind["prev_day_close"].values
    stop_distance = ind["stop_distance"].values

    in_position = False
    stop_level = np.nan
    target_level = np.nan
    pending_extreme_low = np.nan
    pending_extreme_day = None

    for i in range(n):
        day = day_codes[i]

        if in_position:
            hit_stop = low[i] <= stop_level
            hit_target = high[i] >= target_level
            hit_close = times[i] >= _SESSION_CLOSE_TIME
            if hit_stop or hit_target or hit_close:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
                target_level = np.nan
            pending_extreme_low = np.nan
            pending_extreme_day = None
            continue

        # Confirmación: la barra siguiente al extremo cierra por encima del mínimo de esa barra.
        if pending_extreme_day == day and not np.isnan(pending_extreme_low):
            valid = (not math.isnan(prev_day_close[i])) and (not math.isnan(stop_distance[i]))
            if valid and close[i] > pending_extreme_low:
                entries.iloc[i] = True
                in_position = True
                stop_level = low[i] - stop_distance[i]
                target_level = prev_day_close[i]
            pending_extreme_low = np.nan
            pending_extreme_day = None
            continue

        # Detecta un nuevo extremo (hueco excesivo) para confirmarlo en la barra siguiente.
        if extreme_flag[i] == 1.0:
            pending_extreme_low = low[i]
            pending_extreme_day = day
        else:
            pending_extreme_low = np.nan
            pending_extreme_day = None

    return entries, exits