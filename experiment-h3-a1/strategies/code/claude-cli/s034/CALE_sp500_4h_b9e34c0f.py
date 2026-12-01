import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),          # dia de la semana de entrada: 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),           # dia de la semana de salida:  0=lunes ... 4=viernes
    "filtro_semana_previa": (0, 1, "int"), # 0 = sin filtro, 1 = exige retorno negativo en la semana previa cerrada
}

# Tope duro de seguridad (no es parametro libre): si el dia_salida no aparece en la
# semana del trade (ej. feriado), se fuerza el cierre a las _MAX_BARRAS_TRADE barras
# desde la entrada. Con timeframe 4h y semanas habiles L-V, esto cubre con holgura
# toda la distancia posible entre dia_entrada y dia_salida (maximo 4 dias habiles).
_MAX_BARRAS_TRADE = 30


def indicators(df, dia_entrada, dia_salida, filtro_semana_previa):
    idx = df.index

    # Fecha (sin hora) de cada barra y marca de "primera barra de la sesion diaria"
    date_norm = pd.Series(idx.normalize(), index=idx)
    is_first_bar_of_day = (date_norm != date_norm.shift(1)).astype(int)

    # Dia de la semana de cada barra (0=lunes ... 4=viernes)
    dow = pd.Series(idx.dayofweek, index=idx)

    # Semana calendario (lunes a domingo) a la que pertenece cada barra
    week_period = idx.to_period("W-SUN")
    week_period_s = pd.Series(week_period, index=idx)

    # Retorno de cada semana ya cerrada: close de la ultima barra vs open de la primera
    weekly_open = df.groupby(week_period)["open"].first()
    weekly_close = df.groupby(week_period)["close"].last()
    weekly_ret = weekly_close / weekly_open - 1.0

    # Retorno de la semana ANTERIOR (ya completamente cerrada) asignado a la semana
    # actual. shift(1) opera sobre la serie de semanas (pasado -> presente), no sobre
    # barras individuales, por lo que no introduce informacion futura: para cualquier
    # barra de la semana actual, la semana anterior completa ya termino antes de que
    # esta semana comenzara.
    prev_weekly_ret = weekly_ret.shift(1)
    prev_week_ret = week_period_s.map(prev_weekly_ret)
    prev_week_ret = pd.Series(prev_week_ret.values, index=idx)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["prev_week_ret"] = prev_week_ret
    return out


def generate_signals(df, dia_entrada, dia_salida, filtro_semana_previa):
    ind = indicators(df, dia_entrada, dia_salida, filtro_semana_previa)
    dow = ind["dow"]
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)
    prev_week_ret = ind["prev_week_ret"]

    if filtro_semana_previa >= 1:
        cond_semana = (prev_week_ret < 0.0).fillna(False)
    else:
        cond_semana = pd.Series(True, index=df.index)

    # Entrada: primera barra de sesion del dia_entrada, con filtro opcional sobre la
    # semana previa ya cerrada. Solo depende de datos conocidos hasta la barra actual.
    entries = (is_first_bar_of_day & (dow == dia_entrada) & cond_semana).fillna(False)
    entries = entries.astype(bool)

    # Identificador de "trade en curso": se incrementa en cada nueva entrada y se
    # mantiene constante hasta la siguiente. Es causal: usa solo entradas pasadas
    # y la actual.
    trade_id = entries.cumsum()
    in_trade = trade_id > 0

    # Barras transcurridas desde el inicio del trade activo (0 en la propia barra
    # de entrada). Se calcula agrupando por trade_id, que es no decreciente en el
    # tiempo, por lo que el conteo respeta el orden temporal real.
    barras_desde_entrada = df.groupby(trade_id).cumcount()

    # Candidata de salida por calendario: primera barra de sesion del dia_salida
    # posterior a la entrada, dentro del mismo trade.
    candidate_day = (
        is_first_bar_of_day & (dow == dia_salida) & in_trade & (barras_desde_entrada > 0)
    )
    cum_candidate = candidate_day.groupby(trade_id).cumsum()
    exit_by_day = candidate_day & (cum_candidate == 1)

    # Fallback: si esa semana el dia_salida no existe en la muestra (feriado), se
    # fuerza el cierre tras un numero fijo de barras desde la entrada.
    exit_by_timeout = in_trade & (barras_desde_entrada >= _MAX_BARRAS_TRADE)
    cum_timeout = exit_by_timeout.groupby(trade_id).cumsum()
    exit_by_timeout_first = exit_by_timeout & (cum_timeout == 1)

    exits = (exit_by_day | exit_by_timeout_first).fillna(False).astype(bool)

    return entries, exits