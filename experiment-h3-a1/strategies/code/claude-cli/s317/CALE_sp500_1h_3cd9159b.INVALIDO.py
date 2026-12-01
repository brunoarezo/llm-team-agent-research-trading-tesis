import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "debilidad_umbral": (0.005, 0.05, "float"),
    "ma_n": (10, 100, "int"),
    "stop_pct": (0.01, 0.08, "float"),
    "min_barras_semana": (10, 40, "int"),
}


def _week_start_close(df):
    # Cierre de referencia: el cierre de la barra inmediatamente anterior
    # al comienzo de la semana natural en curso (aprox. cierre del viernes
    # previo), usando solo información ya conocida (shift positivo).
    week_id = df.index.to_period("W")
    is_new_week = week_id.values != np.roll(week_id.values, 1)
    is_new_week[0] = True
    prev_close = df["close"].shift(1)
    ref_close = prev_close.where(is_new_week).ffill()
    return ref_close, pd.Series(week_id, index=df.index)


def indicators(df, debilidad_umbral, ma_n, stop_pct, min_barras_semana):
    close = df["close"]

    ref_close, week_id = _week_start_close(df)
    ret_semana = close / ref_close - 1.0

    daily_close = close.resample("1D").last().dropna()
    sma_daily = daily_close.rolling(int(ma_n), min_periods=int(ma_n)).mean()
    sma = sma_daily.reindex(df.index, method="ffill")

    is_thursday = df.index.weekday == 3
    is_friday = df.index.weekday == 4

    # Última barra de cada dia (usada para detectar última barra del jueves/viernes)
    day_id = df.index.to_period("D")
    day_id_next = np.roll(day_id.values, -1)
    day_id_next[-1] = None
    is_last_bar_of_day = day_id.values != day_id_next

    # Contador de barras dentro de la semana en curso, para exigir suficiente
    # información antes de calcular el retorno semanal (evita señales espurias
    # al inicio de semana).
    bar_count_in_week = week_id.groupby(week_id).cumcount() if False else None
    grp = pd.Series(np.arange(len(df)), index=df.index)
    bar_in_week = grp.groupby(week_id.values).cumcount() + 1

    out = pd.DataFrame(index=df.index)
    out["ret_semana"] = ret_semana
    out["sma_daily_on_bar"] = sma
    out["close"] = close
    out["is_thursday_last_bar"] = is_thursday & is_last_bar_of_day
    out["is_friday_last_bar"] = is_friday & is_last_bar_of_day
    out["bar_in_week"] = bar_in_week
    return out


def generate_signals(df, debilidad_umbral, ma_n, stop_pct, min_barras_semana):
    ind = indicators(df, debilidad_umbral, ma_n, stop_pct, min_barras_semana)

    close = df["close"]
    ret_semana = ind["ret_semana"]
    sma = ind["sma_daily_on_bar"]
    is_thu_last = ind["is_thursday_last_bar"]
    is_fri_last = ind["is_friday_last_bar"]
    bar_in_week = ind["bar_in_week"]

    semana_debil = ret_semana < -debilidad_umbral
    mercado_ok = close > sma
    suficientes_barras = bar_in_week >= min_barras_semana

    entries = is_thu_last & semana_debil & mercado_ok & suficientes_barras
    entries = entries.fillna(False)

    exit_por_tiempo = is_fri_last

    entry_price = close.where(entries).ffill()
    stop_hit = close <= entry_price * (1.0 - stop_pct)

    # El stop solo aplica mientras hay una posicion abierta desde la entrada;
    # se resetea al llegar la salida por tiempo (viernes) para no ensuciar
    # la semana siguiente.
    in_position = pd.Series(False, index=df.index)
    pos = False
    entries_arr = entries.values
    exit_time_arr = exit_por_tiempo.values
    stop_arr = stop_hit.fillna(False).values
    exit_final = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if pos:
            if exit_time_arr[i] or stop_arr[i]:
                exit_final[i] = True
                pos = False
        if entries_arr[i] and not pos:
            pos = True

    exits = pd.Series(exit_final, index=df.index)

    return entries, exits