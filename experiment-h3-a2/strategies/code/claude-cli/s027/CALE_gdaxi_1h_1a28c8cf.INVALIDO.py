import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Efecto día de la semana en el DAX: pata larga de lunes/martes tras un
# viernes débil, con filtro de régimen (SMA200) y salida intradía (stop ATR
# o cierre de sesión).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),          # filtro de régimen (≈200)
    "atr_period": (10, 40, "int"),            # ATR para el stop intradía (≈20)
    "atr_stop_mult": (0.4, 2.4, "float"),     # múltiplo de ATR para el stop (≈1.2)
    "close_hour": (10, 20, "int"),            # hora (0-23) a partir de la cual se fuerza el cierre
    "friday_pos_threshold": (0.1, 0.6, "float"),  # umbral "tercio inferior" del rango del viernes
}


def _last_friday_daily_stats(df):
    """
    Construye, de forma causal, el OHLC del ÚLTIMO VIERNES YA CERRADO,
    disponible a partir del siguiente día de negociación (nunca dentro del
    propio viernes en curso).

    Mecanismo:
      1. Se agregan los datos horarios a nivel diario (open/high/low/close
         de cada día completo).
      2. Se aíslan las filas que son viernes.
      3. Se desplaza esa serie UNA fila hacia adelante (shift(1), pasado ->
         presente): el viernes queda "publicado" en la fila del siguiente
         día de negociación (normalmente el lunes), nunca en su propia fila.
      4. Se hace ffill (relleno hacia adelante, causal) para que ese mismo
         viernes siga disponible el martes, miércoles, etc., hasta que el
         siguiente viernes lo reemplace.
    """
    dates = df.index.normalize()
    daily = df.groupby(dates).agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
    )

    friday_mask = daily.index.dayofweek == 4  # 4 = viernes
    fri_vals = daily[["day_open", "day_high", "day_low", "day_close"]].where(friday_mask)

    # Publica el viernes recién cerrado en la fila del siguiente día de negociación
    fri_vals_shifted = fri_vals.shift(1)
    # Lo mantiene vigente (hacia adelante en el tiempo) hasta el próximo viernes
    last_friday = fri_vals_shifted.ffill()

    fri_range = last_friday["day_high"] - last_friday["day_low"]
    last_friday_ret_daily = (last_friday["day_close"] - last_friday["day_open"]) / last_friday["day_open"]
    last_friday_pos_daily = (last_friday["day_close"] - last_friday["day_low"]) / fri_range.replace(0.0, np.nan)

    return dates, last_friday_ret_daily, last_friday_pos_daily


def indicators(df, sma_period, atr_period, atr_stop_mult, close_hour, friday_pos_threshold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Filtro de régimen: media móvil trailing (solo pasado)
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    # ATR trailing clásico, usando el cierre anterior (shift(1) = pasado)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Estadísticas del último viernes cerrado, calculadas de forma causal
    dates, last_friday_ret_daily, last_friday_pos_daily = _last_friday_daily_stats(df)
    last_friday_ret = pd.Series(last_friday_ret_daily.reindex(dates).values, index=df.index)
    last_friday_pos = pd.Series(last_friday_pos_daily.reindex(dates).values, index=df.index)

    # Primera barra del día: compara la fecha actual con la de la barra ANTERIOR
    # (shift(1) = pasado). No requiere conocer si habrá más barras después.
    date_series = pd.Series(dates, index=df.index)
    is_first_bar_of_day = (date_series != date_series.shift(1))
    is_first_bar_of_day.iloc[0] = True

    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "last_friday_ret": last_friday_ret,
            "last_friday_pos_in_range": last_friday_pos,
            "is_first_bar_of_day": is_first_bar_of_day.astype(float),
            "day_of_week": day_of_week,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_period, atr_period, atr_stop_mult, close_hour, friday_pos_threshold):
    ind = indicators(df, sma_period, atr_period, atr_stop_mult, close_hour, friday_pos_threshold)

    close = df["close"].values
    n = len(df)

    is_first_bar = ind["is_first_bar_of_day"].values.astype(bool)
    dow = ind["day_of_week"].values
    hour = ind["hour"].values
    last_fri_ret = ind["last_friday_ret"].values
    last_fri_pos = ind["last_friday_pos_in_range"].values
    sma = ind["sma"].values
    atr = ind["atr"].values

    valid = ~np.isnan(sma) & ~np.isnan(atr) & ~np.isnan(last_fri_ret) & ~np.isnan(last_fri_pos)

    # Setup de entrada: primera barra del lunes o martes, tras un viernes
    # débil (retorno negativo o cierre en el tercio inferior de su rango),
    # y solo en régimen alcista (close > SMA de largo plazo).
    raw_setup = (
        is_first_bar
        & ((dow == 0) | (dow == 1))
        & ((last_fri_ret < 0) | (last_fri_pos < friday_pos_threshold))
        & (close > sma)
        & valid
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_setup[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
        else:
            stop_hit = (not np.isnan(entry_atr)) and (close[i] <= entry_price - atr_stop_mult * entry_atr)
            time_exit = hour[i] >= close_hour
            forced_new_day = is_first_bar[i]  # red de seguridad: nunca dejar overnight
            if stop_hit or time_exit or forced_new_day:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s