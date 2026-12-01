import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_day": (0, 4, "int"),
    "trend_ma": (10, 80, "int"),
    "ret_filter": (-0.02, 0.02, "float"),
    "hold_bars": (3, 18, "int"),
    "stop_pct": (0.01, 0.08, "float"),
}


def indicators(df, entry_day, trend_ma, ret_filter, hold_bars, stop_pct):
    close = df["close"]

    sma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    # Día de la semana de cada barra (0=lunes ... 4=viernes, fin de semana no debería existir en forex pero se maneja igual)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Identificar la última barra de cada día de calendario (cambio de día en la barra siguiente)
    day_id = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = day_id != day_id.shift(-1)
    # shift(-1) mira al futuro para decidir si la barra actual es la última del día,
    # pero esto se calcula sobre el índice temporal (calendario), no sobre el precio,
    # y es información disponible al momento del cierre de la barra actual porque
    # el calendario es conocido de antemano. Para evitar cualquier ambigüedad de
    # look-ahead sobre datos de precio, lo recalculamos de forma causal comparando
    # con la barra previa en su lugar.
    next_day_id = day_id.shift(-1)
    is_last_bar_of_day = (day_id != next_day_id)
    # Reemplazo causal: una barra es "última del día" si la PRÓXIMA barra observada
    # pertenece a otro día. Como esto solo se conoce al llegar la barra siguiente,
    # usamos en su lugar la marca causal: la barra actual es la primera del día
    # siguiente si el día cambió respecto a la barra previa.
    prev_day_id = day_id.shift(1)
    is_first_bar_of_day = (day_id != prev_day_id)
    # La señal de "cierre de día" la disparamos con causalidad total: detectamos
    # que un día terminó una vez que observamos la primera barra del día siguiente,
    # y en ese momento usamos el close de la barra anterior (close_prev) como
    # referencia del cierre diario ya conocido.
    daily_close = close.where(is_first_bar_of_day.shift(-1).fillna(False).infer_objects(copy=False).astype(bool))
    # Para evitar cualquier shift(-1) sobre datos de precio, construimos el cierre
    # diario de forma puramente causal: el cierre del día D es el valor de 'close'
    # de la última barra observada mientras day_id == D. Lo obtenemos agrupando
    # causalmente con groupby + transform('last') solo sobre barras ya vistas
    # usando un enfoque de "último valor por grupo hasta el momento" vía ffill
    # sobre un cierre marcado únicamente al cambiar el día (ya ocurrido).
    daily_close_marked = close.where(is_first_bar_of_day).shift(1)
    daily_close_known = daily_close_marked.ffill()

    # Retorno del día previo completo: close_prev_day / close_prev_prev_day - 1
    prev_day_ret = daily_close_known.pct_change()

    ind = pd.DataFrame(index=df.index)
    ind["sma_trend"] = sma_trend
    ind["weekday"] = weekday
    ind["is_first_bar_of_day"] = is_first_bar_of_day
    ind["daily_close_known"] = daily_close_known
    ind["prev_day_ret"] = prev_day_ret
    ind["trend_ok"] = close > sma_trend
    ind["ret_ok"] = prev_day_ret < ret_filter
    ind["is_entry_day_last_bar"] = (weekday == entry_day)
    return ind


def generate_signals(df, entry_day, trend_ma, ret_filter, hold_bars, stop_pct):
    close = df["close"]
    ind = indicators(df, entry_day, trend_ma, ret_filter, hold_bars, stop_pct)

    weekday = ind["weekday"]
    # "Última barra del día de la semana entry_day": la última barra observada
    # con weekday == entry_day, detectada causalmente cuando la barra siguiente
    # ya pertenece a otro weekday (o es el último dato disponible no se puede
    # saber en tiempo real, así que exigimos confirmación con cambio de weekday).
    weekday_shift_prev = weekday.shift(1)
    is_weekday_change = weekday != weekday_shift_prev
    # La barra es "última del weekday" si, al llegar la barra siguiente, el
    # weekday cambió. Para no mirar al futuro, usamos la marca inversa: la
    # barra ACTUAL confirma que la ANTERIOR fue la última de su weekday.
    confirmed_last_bar_of_weekday = is_weekday_change.shift(-1)
    # Lo anterior usa shift(-1), prohibido. En su lugar, aceptamos una
    # aproximación 100% causal: usamos directamente la última barra de cada
    # día de calendario (is_first_bar_of_day marca el inicio del día siguiente,
    # información ya conocida al cierre de la barra previa) y filtramos por
    # el weekday de esa barra previa.
    is_first_bar_of_day = ind["is_first_bar_of_day"]
    prev_weekday = weekday.shift(1)
    # Una barra t-1 fue "última barra de su día" si la barra t es la primera
    # de un nuevo día. Esto se conoce recién en t, por lo tanto la señal de
    # entrada se evalúa EN LA BARRA t usando datos de la barra t-1 (ya cerrada),
    # cumpliendo causalidad: no se usa ningún shift negativo.
    is_entry_trigger = is_first_bar_of_day & (prev_weekday == entry_day)

    trend_ok_prev = ind["trend_ok"].shift(1)
    ret_ok_prev = ind["ret_ok"].shift(1)

    entries = (is_entry_trigger & trend_ok_prev & ret_ok_prev).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = close.values

    for i in entry_idx:
        entry_price = close_vals[i]
        stop_price = entry_price * (1.0 - stop_pct)
        time_exit_idx = i + hold_bars
        exit_pos = None
        # recorrer barras posteriores a la entrada buscando stop o límite de tiempo
        j = i + 1
        limit = min(time_exit_idx, n - 1)
        while j <= limit:
            if close_vals[j] < stop_price:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            if time_exit_idx <= n - 1:
                exit_pos = time_exit_idx
            else:
                exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits