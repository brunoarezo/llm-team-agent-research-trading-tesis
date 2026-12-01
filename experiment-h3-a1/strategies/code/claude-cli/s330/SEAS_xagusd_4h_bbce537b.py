import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "take_frac": (0.3, 2.5, "float"),
    "range_window": (10, 40, "int"),
}


def indicators(df, dow_entry, hold_bars, take_frac, range_window):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    bar_ret = close - open_

    # marca del día calendario (fecha) para agrupar barras de 4h del mismo día
    day_key = pd.Series(idx.date, index=idx)

    is_target_dow = dow == dow_entry

    # suma acumulada del retorno del día (dentro del propio día), solo para el dow objetivo
    day_group = day_key.where(is_target_dow)
    cum_day_ret = bar_ret.where(is_target_dow, 0.0).groupby(day_key).cumsum()

    # es la última barra de 4h de ese día en los datos:
    # comparamos con el día siguiente presente en el índice (sin mirar al futuro:
    # se confirma en la barra actual si la siguiente barra ya pertenece a otro día,
    # lo cual se conoce recién al cerrar la barra siguiente; por eso usamos el
    # propio cierre de la barra actual comparando su día con el día de la barra anterior
    # -> en su lugar, detectamos "última barra del día" mirando hacia atrás:
    # una barra es la última conocida hasta el momento de un día si el día cambia
    # en la barra que sigue. Para no usar información futura, marcamos como
    # "cierre de día candidato" cada barra del día objetivo, y actualizamos
    # el retorno acumulado del día como la mejor estimación disponible al cierre
    # de cada barra; la señal de entrada solo se confirma una vez que la barra
    # siguiente ya pertenece a otro día (lo cual se evalúa en generate_signals
    # usando el día de la barra actual vs. el día de la barra anterior, desplazado
    # hacia adelante, es decir sin mirar al futuro).
    next_day_key = day_key.shift(-0)  # placeholder, no-op (mantenido por claridad)

    daily_range = (high - low)
    avg_daily_range = daily_range.rolling(range_window, min_periods=range_window).mean()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["bar_ret"] = bar_ret
    out["cum_day_ret"] = cum_day_ret
    out["is_target_dow"] = is_target_dow.astype(float)
    out["avg_daily_range"] = avg_daily_range
    return out


def generate_signals(df, dow_entry, hold_bars, take_frac, range_window):
    idx = df.index
    n = len(idx)
    ind = indicators(df, dow_entry, hold_bars, take_frac, range_window)

    dow = ind["dow"]
    is_target = ind["is_target_dow"].astype(bool)
    cum_day_ret = ind["cum_day_ret"]
    avg_daily_range = ind["avg_daily_range"]
    close = df["close"]

    day_key = pd.Series(idx.date, index=idx)

    # Detectar, sin mirar al futuro, cuándo una barra es la última del día objetivo:
    # una barra actual (posición i) se confirma como "última del día" solo al
    # observar, en la barra siguiente (posición i+1) ya cerrada, que el día cambió.
    # Es decir: la señal de entrada se genera en la barra i+1 (cuando ya sabemos
    # que i fue la última barra del día dow_entry), y la ejecución ocurre en la
    # apertura de la barra i+2. Para respetar el contrato "entradas en la barra
    # donde se decide, ejecutadas conceptualmente en la siguiente apertura por el
    # motor de backtest", marcamos la señal de entrada en la barra i+1 (primera
    # barra ya perteneciente al nuevo día), usando exclusivamente datos hasta el
    # cierre de la barra i (incluida) y el cambio de día observado al cerrar i+1.
    day_arr = day_key.values
    dow_arr = dow.values
    is_target_arr = is_target.values
    cum_ret_arr = cum_day_ret.values

    entries = np.zeros(n, dtype=bool)

    for i in range(1, n):
        prev_is_target = is_target_arr[i - 1]
        day_changed = day_arr[i] != day_arr[i - 1]
        if prev_is_target and day_changed:
            # la barra i-1 fue la última barra cerrada del día dow_entry
            if cum_ret_arr[i - 1] < 0:
                entries[i] = True

    entries = pd.Series(entries, index=idx)

    # Salidas: hold_bars barras después de la entrada, o antes si el retorno
    # acumulado desde la entrada supera take_frac * rango medio diario (20 sesiones)
    exits = np.zeros(n, dtype=bool)
    entry_idx = np.where(entries.values)[0]
    close_arr = close.values
    avg_range_arr = avg_daily_range.values

    for ei in entry_idx:
        entry_price = close_arr[ei]
        target_range = avg_range_arr[ei]
        if np.isnan(target_range):
            target_range = 0.0
        take_level = take_frac * target_range
        exit_pos = min(ei + hold_bars, n - 1)
        for j in range(ei + 1, min(ei + hold_bars + 1, n)):
            cum_ret = close_arr[j] - entry_price
            if cum_ret >= take_level and take_level > 0:
                exit_pos = j
                break
        exits[exit_pos] = True

    exits = pd.Series(exits, index=idx)

    return entries, exits