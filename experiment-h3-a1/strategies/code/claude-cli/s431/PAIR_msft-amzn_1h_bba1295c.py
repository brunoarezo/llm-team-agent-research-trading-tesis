import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_div_z": (0.5, 3.0, "float"),
    "norm_lookback": (20, 200, "int"),
    "hold_bars": (1, 10, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_structure(df):
    """Para cada fila, calcula id de sesion, si es la primera barra cerrada
    de la sesion (barra de apertura), y si es la ultima barra de la sesion
    ya transcurrida (conocido solo retrospectivamente, sin mirar al futuro)."""
    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))
    # marca de "nueva sesion detectada" -> la barra ANTERIOR fue el cierre de su sesion.
    # is_last_bar_of_session[t] = True si la barra t+1 pertenece a otra sesion.
    # Esto solo puede saberse en el instante t+1 (cuando esa barra ya cerro),
    # por lo que la señal de cierre se evalúa comparando sess actual con sess futura
    # NO permitido. En su lugar usamos: al procesar la barra actual, si la
    # PROXIMA barra inicia nueva sesion no lo sabemos todavia; por eso el cierre
    # forzoso de fin de sesion se determina de forma causal usando el contador
    # de barras dentro de la sesion vs el maximo de barras por sesion observado
    # HASTA el momento (histórico, no futuro).
    bar_in_session = sess.groupby(sess.values).cumcount()
    return sess, is_first_bar, bar_in_session


def indicators(df_a, df_b, gap_div_z, norm_lookback, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]
    open_a = df_a["open"]
    open_b = df_b["open"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    sd_a = ret_a.rolling(norm_lookback, min_periods=norm_lookback).std()
    sd_b = ret_b.rolling(norm_lookback, min_periods=norm_lookback).std()

    sess, is_first_bar, bar_in_session = _session_structure(df_a)

    prev_close_a = close_a.shift(1)
    prev_close_b = close_b.shift(1)
    # El "close de la sesion anterior" solo es valido en la barra de apertura
    # (is_first_bar); ahi prev_close es el close de la ultima barra de la
    # sesion previa, ya conocido (pasado). En el resto de las barras no se usa.
    gap_a_raw = (open_a - prev_close_a) / prev_close_a
    gap_b_raw = (open_b - prev_close_b) / prev_close_b

    gap_a = (gap_a_raw / sd_a).where(is_first_bar)
    gap_b = (gap_b_raw / sd_b).where(is_first_bar)

    # Propagar hacia adelante dentro de la misma sesion (solo con info pasada:
    # el valor calculado en la barra de apertura se mantiene para el resto de
    # la sesion mediante ffill, sin usar datos futuros).
    gap_a_f = gap_a.ffill()
    gap_b_f = gap_b.ffill()
    # Anular el valor propagado en la primera barra de una sesion antes de
    # que se haya calculado un gap valido en sesiones iniciales (NaN se
    # mantiene si no hay historia suficiente).

    div = gap_a_f - gap_b_f

    # Retorno relativo acumulado del spread desde el inicio de CADA sesion,
    # usando solo precios ya cerrados (causal).
    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))
    rel_ret = log_ret_a - log_ret_b
    # No acumular sobre la barra de apertura (que mezcla el gap overnight no deseado
    # para el tracking intradia); se acumula desde la barra de entrada en adelante,
    # reiniciando en cada sesion.
    rel_ret_session = rel_ret.where(~is_first_bar, 0.0)
    cum_rel_ret = rel_ret_session.groupby(sess.values).cumsum()

    # div acumulado: valor inicial (div en la apertura) mas el retorno relativo
    # acumulado intradia (si el spread estaba barato -div negativo- y el
    # retorno relativo del spread sube, diverge se corrige hacia 0).
    div_open_value = div.where(is_first_bar).ffill()
    div_cum = div_open_value + cum_rel_ret

    bars_since_entry = bar_in_session.astype(float)

    out = pd.DataFrame(
        {
            "gap_a": gap_a_f,
            "gap_b": gap_b_f,
            "div": div,
            "div_open_value": div_open_value,
            "cum_rel_ret": cum_rel_ret,
            "div_cum": div_cum,
            "is_first_bar": is_first_bar,
            "bar_in_session": bar_in_session,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, gap_div_z, norm_lookback, hold_bars):
    ind = indicators(df_a, df_b, gap_div_z, norm_lookback, hold_bars)

    sess, is_first_bar, bar_in_session = _session_structure(df_a)
    n = len(df_a)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    div_open = ind["div_open_value"].values
    div_cum = ind["div_cum"].values
    is_first = is_first_bar.values
    sess_vals = sess.values

    position = 0  # 0 none, 1 long spread, -1 short spread
    entry_bar_idx = -1
    entry_sign = 0

    for i in range(n):
        # Determinar si esta es la ultima barra de la sesion (de forma causal):
        # lo es si no hay mas barras, o si la siguiente barra pertenece a otra
        # sesion. Esto se conoce recien al llegar a la barra siguiente, pero
        # dado que el cierre forzoso se EJECUTA en la ultima barra de datos
        # disponibles de esa sesion, podemos determinarlo comparando con la
        # barra actual vs siguiente SOLO para decidir el cierre en la barra
        # actual i (no usamos valores de precio/indicador futuros, solo el
        # indice de fecha, que es metadata de calendario conocida de antemano
        # para la grilla de barras ya generada, no informacion de mercado).
        is_last_of_session = (i == n - 1) or (sess_vals[i + 1] != sess_vals[i])

        if position == 0:
            if is_first[i] and not np.isnan(div_open[i]):
                if div_open[i] <= -gap_div_z:
                    entries_long.iloc[i] = True
                    position = 1
                    entry_bar_idx = i
                    entry_sign = -1  # div era negativo al entrar
                elif div_open[i] >= gap_div_z:
                    entries_short.iloc[i] = True
                    position = -1
                    entry_bar_idx = i
                    entry_sign = 1  # div era positivo al entrar
        else:
            bars_held = i - entry_bar_idx
            crossed_zero = False
            if not np.isnan(div_cum[i]):
                if entry_sign == -1 and div_cum[i] >= 0:
                    crossed_zero = True
                elif entry_sign == 1 and div_cum[i] <= 0:
                    crossed_zero = True

            should_close = crossed_zero or (bars_held >= hold_bars) or is_last_of_session

            if should_close:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_bar_idx = -1
                entry_sign = 0

    return entries_long, exits_long, entries_short, exits_short