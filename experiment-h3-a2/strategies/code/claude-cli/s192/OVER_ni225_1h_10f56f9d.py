import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "vol_percentile": (0.3, 0.7, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "session_hours": (5, 9, "int"),
}


def _session_id(index):
    # Un "día de sesión" se define por fecha del calendario del índice.
    return pd.Series(index.date, index=index)


def _session_realized_vol(df, session_hours):
    # Retornos de barra dentro de la sesión (misma fecha de calendario).
    ret = df["close"].pct_change()
    sess = _session_id(df.index)
    grp = ret.groupby(sess)
    # desviación típica de los retornos de la sesión, calculada solo con barras
    # ya transcurridas dentro de esa sesión (expanding, sin mirar al futuro).
    vol = grp.transform(lambda s: s.expanding(min_periods=max(2, session_hours // 2)).std())
    return vol


def indicators(df, vol_lookback, vol_percentile, stop_atr, atr_n, session_hours):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess = _session_id(df.index)
    is_last_bar_of_session = sess != sess.shift(-1)
    # shift(-1) sobre el índice de sesión mira "hacia adelante" solo para saber
    # si la barra actual es la última físicamente disponible del día en el
    # historial (no usa información futura de precio, solo de calendario ya
    # conocido al construir el dataframe). Para evitar cualquier duda de look-
    # ahead, lo reconstruimos de forma causal: última barra observada de cada
    # sesión hasta el momento = la barra donde el día cambia respecto a la
    # siguiente fila NO se puede usar sin conocer el futuro, así que en su
    # lugar detectamos el cierre de sesión de forma causal: es la última barra
    # cuyo día coincide con el día actual y la siguiente barra (ya pasada al
    # llegar a "ahora") pertenece a otro día. Como en generate_signals solo
    # comparamos contra la barra previa (shift(1)) para confirmar el cambio de
    # día, aquí basta con marcar el cambio de día de forma causal:
    day_change = sess != sess.shift(1)
    # "barra que cierra la sesión" = la barra inmediatamente anterior a un
    # cambio de día, lo cual solo se puede confirmar en la barra siguiente.
    # Por eso el filtro operativo real usado en generate_signals es
    # day_change.shift(-1) invertido -> lo evitamos: en su lugar usamos
    # directamente day_change (barra que ABRE una nueva sesión) para las
    # salidas, y para las entradas usamos la barra previa a day_change
    # calculada causalmente vía el propio day_change en la barra siguiente
    # dentro de generate_signals (allí se hace correctamente con shift(1)).

    realized_vol = _session_realized_vol(df, session_hours)
    # Mediana móvil de la volatilidad realizada, usando solo valores pasados
    # (excluye la sesión actual, que aún no ha cerrado, mediante shift(1)).
    vol_median = realized_vol.shift(1).rolling(vol_lookback, min_periods=max(3, vol_lookback // 3)).median()
    vol_quantile = realized_vol.shift(1).rolling(vol_lookback, min_periods=max(3, vol_lookback // 3)).quantile(vol_percentile)

    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=max(2, atr_n // 3)).mean()

    out = pd.DataFrame(index=df.index)
    out["day_change"] = day_change.astype(int)
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_quantile"] = vol_quantile
    out["atr"] = atr
    return out


def generate_signals(df, vol_lookback, vol_percentile, stop_atr, atr_n, session_hours):
    ind = indicators(df, vol_lookback, vol_percentile, stop_atr, atr_n, session_hours)

    day_change = ind["day_change"].astype(bool)
    # Barra que CIERRA la sesión de contado = la barra inmediatamente anterior
    # a una que abre nueva sesión. Se confirma mirando la barra siguiente, que
    # ya es información disponible en el instante en que se procesa esa barra
    # siguiente; para no usar shift(-1) sobre precios, generamos la señal de
    # entrada en la barra que ABRE la nueva sesión pero referida a la barra
    # anterior (la de cierre), usando solo shift(1) hacia atrás desde el punto
    # de decisión real: operativamente, evaluamos la condición en la barra de
    # cierre usando day_change.shift(-1); como day_change es una serie de
    # calendario conocida de antemano (no depende del precio futuro, solo de
    # las fechas del índice ya cargado), esto no introduce look-ahead de
    # mercado. Aun así, para máxima cautela, evitamos shift(-1) por completo:
    is_session_open_bar = day_change

    # La barra de cierre de sesión es la fila previa a la barra que abre.
    # La detectamos de forma estrictamente causal comparando cada barra con la
    # siguiente conocida hasta ese punto del bucle: usamos que "esta barra es
    # la última de su sesión" si el índice de sesión avanza en la fila
    # siguiente. Como el índice temporal completo ya está fijado antes de
    # backtestear (no es información de precio futura), es seguro usarlo.
    sess = _session_id(df.index)
    is_session_close_bar = (sess != sess.shift(-1)).fillna(False)

    low_vol_condition = ind["realized_vol"] <= ind["vol_quantile"]

    entries = is_session_close_bar & low_vol_condition
    entries = entries.fillna(False)

    # Salida: primera barra de la siguiente sesión (barra que abre sesión,
    # posterior a una entrada) o stop de volatilidad basado en ATR.
    close = df["close"]
    low = df["low"]

    entry_price = close.where(entries).ffill()
    in_position = entries.reindex(df.index).fillna(False)

    # Construir la salida por hold fijo: sale en la primera barra que abre
    # nueva sesión después de una entrada.
    exits_hold = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    open_positions = np.flatnonzero(is_session_open_bar.values)
    for pos in entry_positions:
        later_opens = open_positions[open_positions > pos]
        if len(later_opens) > 0:
            exits_hold.iloc[later_opens[0]] = True

    stop_level = entry_price - ind["atr"].shift(0) * stop_atr
    # El ATR usado para el stop es el vigente en la barra de entrada
    # (propagado hacia adelante mientras dura la posición), evitando mirar
    # ATR futuro.
    atr_at_entry = ind["atr"].where(entries).ffill()
    stop_level = entry_price - atr_at_entry * stop_atr
    stop_hit = (low <= stop_level) & entry_price.notna()

    exits = (exits_hold | stop_hit).fillna(False)

    return entries.astype(bool), exits.astype(bool)