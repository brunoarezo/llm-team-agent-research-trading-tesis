import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.1, 2.5, "float"),
    "ventana_vol": (10, 80, "int"),
    "hold_barras": (2, 24, "int"),
    "ventana_objetivo": (4, 30, "int"),
}


def _daily_stats(df, ventana_vol):
    # Cierre diario: último cierre YA OBSERVADO de cada día calendario.
    # No usa ninguna barra futura: solo agrega barras intradía de ese mismo día,
    # todas ellas anteriores o iguales a la barra evaluada en ese día.
    dates = df.index.normalize()
    daily_close = df["close"].groupby(dates).last().sort_index()
    daily_ret = daily_close.pct_change()
    # Volatilidad diaria usando SOLO retornos de días estrictamente anteriores
    # al día evaluado (shift(1) antes del rolling, para no incluir el propio
    # retorno del día en su propio umbral de volatilidad).
    daily_vol = daily_ret.shift(1).rolling(ventana_vol, min_periods=ventana_vol).std()
    return daily_ret, daily_vol


def _map_prev_day_to_bars(df, daily_series):
    # Desplaza la serie DIARIA una posición hacia adelante (shift(1), un lag,
    # nunca un shift negativo) de forma que, en la fila del día d, quede el
    # valor del día de cotización inmediatamente anterior (d-1, "el viernes").
    # Ese valor ya está cerrado y materializado antes de que empiece el día d,
    # por lo que no hay información futura. Luego se difunde (reindex) a
    # TODAS las barras intradía de cada día, repitiendo el mismo valor ya
    # conocido de antemano para ese día.
    shifted = daily_series.shift(1)
    dates = df.index.normalize()
    mapped = shifted.reindex(dates)
    mapped.index = df.index
    return mapped


def indicators(df, umbral_debilidad, ventana_vol, hold_barras, ventana_objetivo):
    daily_ret, daily_vol = _daily_stats(df, ventana_vol)

    prev_day_ret = _map_prev_day_to_bars(df, daily_ret)
    prev_day_vol = _map_prev_day_to_bars(df, daily_vol)

    dates = df.index.normalize()
    dates_series = pd.Series(dates.values, index=df.index)
    is_first_bar_of_day = dates_series.ne(dates_series.shift(1))
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_first_bar_of_week = (is_first_bar_of_day & (weekday == 0)).astype(float)

    z_score = prev_day_ret / prev_day_vol.replace(0.0, np.nan)

    # Máximo de las `ventana_objetivo` barras PREVIAS a la barra actual
    # (shift(1) excluye la propia barra; solo pasado).
    target_high = df["high"].shift(1).rolling(ventana_objetivo, min_periods=ventana_objetivo).max()

    out = pd.DataFrame(index=df.index)
    out["prev_day_ret"] = prev_day_ret
    out["prev_day_vol"] = prev_day_vol
    out["z_score"] = z_score
    out["is_first_bar_of_week"] = is_first_bar_of_week
    out["target_high"] = target_high
    return out


def generate_signals(df, umbral_debilidad, ventana_vol, hold_barras, ventana_objetivo):
    ind = indicators(df, umbral_debilidad, ventana_vol, hold_barras, ventana_objetivo)

    n = len(df)
    idx = df.index
    highs = df["high"].values

    is_first_bar_of_week = ind["is_first_bar_of_week"].fillna(0.0) > 0.5
    z_score = ind["z_score"]
    weak_friday = (z_score < -umbral_debilidad).fillna(False)

    # Posición mínima en el array para tener `ventana_objetivo` barras de
    # historia completa disponibles (todas pasadas) antes de poder fijar el
    # objetivo de salida en el momento de la entrada.
    positions = np.arange(n)
    enough_history = positions >= ventana_objetivo

    entry_mask = (is_first_bar_of_week & weak_friday & pd.Series(enough_history, index=idx)).values

    entries = pd.Series(entry_mask, index=idx)
    exit_arr = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entry_mask)

    for pos in entry_positions:
        start = pos - ventana_objetivo
        # Objetivo FIJO calculado una sola vez, con barras estrictamente
        # anteriores a la entrada (ya cerradas en el momento de entrar).
        target = highs[start:pos].max()
        hold_exit_pos = pos + hold_barras

        exit_pos = None
        j = pos + 1
        while j < n:
            if highs[j] > target:
                exit_pos = j
                break
            if j >= hold_exit_pos:
                exit_pos = j
                break
            j += 1

        if exit_pos is None:
            exit_pos = n - 1

        exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=idx)

    return entries.fillna(False), exits.fillna(False)