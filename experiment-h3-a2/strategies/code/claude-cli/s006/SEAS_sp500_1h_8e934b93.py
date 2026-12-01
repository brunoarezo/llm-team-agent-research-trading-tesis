import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de riesgo de fin de semana en el S&P 500
# Largo desde el cierre de la última barra "de viernes" (identificada por su
# hora de calendario, no por comparación con barras futuras) hasta el cierre
# de la K-ésima barra tras la reapertura semanal, con filtro de tendencia
# (SMA) y stop de protección.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),        # filtro de tendencia (centrado en 200)
    "stop_pct": (0.005, 0.05, "float"),     # stop de protección intra-posición
    "k_bars_monday": (1, 12, "int"),        # nº de barras tras la reapertura para salir
    "friday_close_hour": (9, 23, "int"),    # hora (0-23) que identifica el cierre del viernes
}


def _week_structure(df):
    """
    Construye, de forma exclusivamente causal (solo mirando hacia atrás),
    la estructura de calendario necesaria:
      - dow, hour: atributos propios de cada barra (no dependen de vecinos).
      - is_reopen: primera barra de la sesión que sigue a un viernes (lunes,
        o martes si el lunes fue festivo). Se detecta comparando la barra
        actual con la barra INMEDIATAMENTE ANTERIOR (shift(1), es decir,
        información ya ocurrida), nunca con la siguiente.
      - week_id / bars_since_reopen: contadores acumulativos hacia adelante
        en el tiempo (cumsum / cumcount), que en cada barra solo usan datos
        de esa barra y de las anteriores.
    """
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.date, index=idx)

    prev_dow = dow.shift(1)          # barra anterior (pasado), permitido
    prev_date = date.shift(1)        # barra anterior (pasado), permitido

    new_day = date != prev_date
    # reapertura semanal = primer bar de un día nuevo cuyo bar anterior fue viernes
    is_reopen = new_day & (prev_dow == 4) & (dow != 4)
    is_reopen = is_reopen.fillna(False)

    week_id = is_reopen.cumsum()                       # solo pasado+presente
    bars_since_reopen = df.groupby(week_id).cumcount()  # cuenta hacia adelante, causal

    return dow, hour, is_reopen, week_id, bars_since_reopen


def indicators(df, sma_period, stop_pct, k_bars_monday, friday_close_hour):
    close = df["close"]

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    sma_ratio = close / sma - 1.0

    dow, hour, is_reopen, week_id, bars_since_reopen = _week_structure(df)

    # barra de "cierre de viernes": se identifica únicamente por atributos
    # propios de la barra (día de la semana + hora de calendario), sin mirar
    # ninguna barra posterior.
    is_friday_close = (dow == 4) & (hour == friday_close_hour)

    entries_raw = is_friday_close & (close > sma)

    scheduled_exit = (bars_since_reopen == k_bars_monday) & (week_id > 0)

    # precio de entrada, propagado hacia adelante SOLO dentro de cada ciclo
    # (un ciclo termina en la barra de salida programada); shift(1)+cumsum+ffill
    # son todas operaciones que solo usan pasado.
    cycle_reset = scheduled_exit.shift(1).fillna(False)
    cycle_id = cycle_reset.cumsum()
    entry_price_raw = close.where(entries_raw)
    entry_price_ffill = entry_price_raw.groupby(cycle_id).ffill()

    dist_to_stop = close / entry_price_ffill - 1.0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_ratio"] = sma_ratio
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["is_reopen"] = is_reopen.astype(int)
    out["week_id"] = week_id.astype(float)
    out["bars_since_reopen"] = bars_since_reopen.astype(float)
    out["is_friday_close"] = is_friday_close.astype(int)
    out["entry_price_ffill"] = entry_price_ffill
    out["dist_to_stop"] = dist_to_stop
    return out


def generate_signals(df, sma_period, stop_pct, k_bars_monday, friday_close_hour):
    close = df["close"]

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    dow, hour, is_reopen, week_id, bars_since_reopen = _week_structure(df)

    is_friday_close = (dow == 4) & (hour == friday_close_hour)
    entries = (is_friday_close & (close > sma)).fillna(False)

    scheduled_exit = (bars_since_reopen == k_bars_monday) & (week_id > 0)

    cycle_reset = scheduled_exit.shift(1).fillna(False)
    cycle_id = cycle_reset.cumsum()
    entry_price_raw = close.where(entries)
    entry_price_ffill = entry_price_raw.groupby(cycle_id).ffill()

    stop_hit = close < entry_price_ffill * (1.0 - stop_pct)

    exits = (scheduled_exit | stop_hit.fillna(False)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits