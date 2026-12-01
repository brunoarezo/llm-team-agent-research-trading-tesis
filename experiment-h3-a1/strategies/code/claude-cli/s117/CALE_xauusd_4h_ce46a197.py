import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 1, "int"),      # 0=lunes, 1=martes
    "umbral_retorno": (-0.02, 0.02, "float"),  # umbral R sobre retorno de la sesión previa
    "barras_holding": (2, 12, "int"), # H: barras en 4h a mantener la posición (equiv ~1 día = 6 barras)
    "periodo_media": (5, 40, "int"),  # M: media móvil de referencia para salida anticipada
}


def indicators(df, dia_semana, umbral_retorno, barras_holding, periodo_media):
    close = df["close"]

    # Retorno de la barra actual (para reconstruir el retorno "de sesión previa" sin mirar al futuro)
    ret = close.pct_change()

    # Día de la semana de cada barra (0=lunes ... 6=domingo)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Media móvil de M barras, solo con información pasada
    sma = close.rolling(window=periodo_media, min_periods=periodo_media).mean()

    # Marca de la primera barra de cada día calendario (para saber cuándo "empieza" el día D)
    day_id = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = day_id != day_id.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["dow"] = dow
    out["sma"] = sma
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, dia_semana, umbral_retorno, barras_holding, periodo_media):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_semana, umbral_retorno, barras_holding, periodo_media)
    ret = ind["ret"]
    dow = ind["dow"].astype(int)
    sma = ind["sma"]
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)

    day_id = pd.Series(df.index.date, index=df.index)

    # Retorno de la sesión previa completa (viernes): acumulado de las barras del día calendario
    # inmediatamente anterior al día actual, calculado solo con datos ya cerrados.
    # Aproximación causal: retorno diario = producto de (1+ret) intradía agrupado por día calendario,
    # tomado en la última barra de cada día (shift(1) a nivel de barra, sin mirar al futuro).
    log_ret = np.log(close / close.shift(1))
    daily_cum_log_ret = log_ret.groupby(day_id).cumsum()
    # último valor conocido de cada día calendario, propagado hacia adelante solo con datos pasados
    is_last_known_of_day = day_id != day_id.shift(-1)
    # Para evitar shift(-1): usamos que el día cambia -> la barra anterior fue la última del día previo.
    day_changed = day_id != day_id.shift(1)
    prev_day_final_ret = daily_cum_log_ret.shift(1).where(day_changed)
    prev_day_final_ret = prev_day_final_ret.ffill()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_pending_next_bar = False

    for i in range(n):
        current_dow = dow.iloc[i]
        first_bar_today = bool(is_first_bar_of_day.iloc[i])
        prev_session_ret = prev_day_final_ret.iloc[i]

        # Gestión de salida si estamos en posición
        if in_position:
            bars_held += 1
            exit_by_time = bars_held >= barras_holding
            exit_by_sma = (not np.isnan(sma.iloc[i])) and (close.iloc[i] > sma.iloc[i])
            if exit_by_time or exit_by_sma:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

        # Si había una señal pendiente de la barra anterior (primera barra completada del día D),
        # entramos en la apertura de esta barra.
        if entry_pending_next_bar and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_pending_next_bar = False
        elif entry_pending_next_bar and in_position:
            entry_pending_next_bar = False

        # Detectar si ESTA barra es la primera barra completada del día D con condición cumplida,
        # para generar entrada en la SIGUIENTE barra (apertura de la barra siguiente).
        if (
            first_bar_today
            and current_dow == dia_semana
            and not np.isnan(prev_session_ret)
            and prev_session_ret <= umbral_retorno
            and not in_position
        ):
            entry_pending_next_bar = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits