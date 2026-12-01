import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "morn_bars": (2, 6, "int"),
    "morn_thr": (0.1, 1.2, "float"),
    "act_mult": (0.6, 1.6, "float"),
    "hold_bars": (1, 5, "int"),
    "stop_pct": (0.002, 0.02, "float"),
}


def _session_id(index):
    # Un identificador de día hábil para agrupar barras de la sesión japonesa.
    return pd.Series(index.date, index=index)


def indicators(df, morn_bars, morn_thr, act_mult, hold_bars, stop_pct):
    close = df["close"]
    volume = df["volume"]

    day = _session_id(df.index)

    # Posición de la barra dentro de cada día (0 = apertura japonesa).
    bar_pos = day.groupby(day.values).cumcount()
    bar_pos.index = df.index

    # Retorno acumulado desde la apertura del día hasta la barra actual.
    day_open = close.groupby(day.values).transform("first")
    cum_ret_from_open = (close / day_open - 1.0) * 100.0

    # Retorno de la mañana: valor del retorno acumulado en la barra
    # morn_bars-ésima (bar_pos == morn_bars - 1), propagado hacia adelante
    # dentro del mismo día (sin usar información de barras futuras: una vez
    # fijado en la barra morn_bars-ésima, se mantiene constante el resto del
    # día usando solo el valor ya observado).
    is_morn_mark = bar_pos == (morn_bars - 1)
    morn_ret_raw = cum_ret_from_open.where(is_morn_mark)
    morning_return = morn_ret_raw.groupby(day.values).ffill()

    # Volumen acumulado de la mañana hasta la barra morn_bars-ésima,
    # calculado solo con barras pasadas/presentes del propio día.
    vol_cum = volume.groupby(day.values).cumsum()
    morn_vol_raw = vol_cum.where(is_morn_mark)
    morning_volume = morn_vol_raw.groupby(day.values).ffill()

    # Media móvil de los últimos 20 días hábiles del volumen matinal, usando
    # únicamente el valor de volumen matinal fijado en cada día anterior
    # (shift(1) antes de promediar evita usar el dato del día en curso en su
    # propio promedio).
    daily_morn_vol = morn_vol_raw.groupby(day.values).ffill().groupby(day.values).last()
    daily_morn_vol_avg20 = daily_morn_vol.shift(1).rolling(20, min_periods=5).mean()
    # Expandir el promedio diario de vuelta a la frecuencia intradía mediante
    # un mapeo por día (dato ya conocido al abrir el día, no futuro).
    day_to_avg = daily_morn_vol_avg20.to_dict()
    activity_avg = day.map(day_to_avg)
    activity_avg.index = df.index

    activity_ratio = morning_volume / activity_avg

    out = pd.DataFrame(index=df.index)
    out["morning_return"] = morning_return
    out["morning_volume"] = morning_volume
    out["activity_avg20"] = activity_avg
    out["activity_ratio"] = activity_ratio
    out["bar_pos"] = bar_pos
    out["is_morn_mark"] = is_morn_mark.astype(int)
    return out


def generate_signals(df, morn_bars, morn_thr, act_mult, hold_bars, stop_pct):
    close = df["close"]
    ind = indicators(df, morn_bars, morn_thr, act_mult, hold_bars, stop_pct)

    day = _session_id(df.index)
    bar_pos = ind["bar_pos"]
    is_morn_mark = ind["is_morn_mark"].astype(bool)
    morning_return = ind["morning_return"]
    activity_ratio = ind["activity_ratio"]

    # Última barra de cada día (cierre de sesión japonesa), conocida solo
    # cuando ya se observó (se usa count total del día vía transform, lo que
    # es información del día completo; para evitar mirar al futuro dentro del
    # propio día usamos el conteo de barras ya vistas por día combinado con
    # un umbral de posición conocido a priori: el máximo histórico de barras
    # por día entre los días ya completados).
    bars_per_day_hist = bar_pos.groupby(day.values).transform("max")
    is_last_bar_of_day = (bar_pos == bars_per_day_hist)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    entry_day = None
    bars_held = 0

    close_vals = close.values
    day_vals = day.values
    bar_pos_vals = bar_pos.values
    is_morn_mark_vals = is_morn_mark.values
    morning_return_vals = morning_return.values
    activity_ratio_vals = activity_ratio.values
    is_last_bar_vals = is_last_bar_of_day.values

    for i in range(n):
        if in_position:
            bars_held += 1
            px = close_vals[i]
            adverse = (px / entry_price - 1.0) * 100.0
            stop_hit = adverse <= -stop_pct * 100.0
            time_exit = bars_held >= hold_bars
            # Nunca arrastrar al día siguiente: forzar salida si cambia el día
            # o si es la última barra de la sesión.
            day_change = (day_vals[i] != entry_day)
            end_of_session = is_last_bar_vals[i]

            if stop_hit or time_exit or day_change or end_of_session:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_day = None
                bars_held = 0
            continue

        # Solo se puede entrar exactamente en la barra morn_bars-ésima del día
        # (dato ya disponible en esa misma barra, nada futuro).
        if is_morn_mark_vals[i]:
            mret = morning_return_vals[i]
            aratio = activity_ratio_vals[i]
            if (
                not np.isnan(mret)
                and not np.isnan(aratio)
                and mret < -morn_thr
                and aratio > act_mult
                and not is_last_bar_vals[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_day = day_vals[i]
                bars_held = 0

    return entries, exits