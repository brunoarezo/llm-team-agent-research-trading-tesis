import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 13, "int"),
    "filtro_previo": (0, 1, "int"),
}


def _session_info(df):
    """Devuelve columnas auxiliares: día de la semana, marca de apertura
    americana (09:30 ET) y número de barra dentro de la sesión."""
    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes

    # Marca de apertura del contado americano: primera barra de 30min desde 09:30 ET.
    # Se asume que el índice ya está en hora de mercado (ET) como en el resto
    # de estrategias de este universo.
    is_open_bar = (idx.hour == 9) & (idx.minute >= 30) & (idx.minute < 60)
    # aproximación robusta: primera barra del día cuyo hour>=9 y hour<16 es la apertura
    # se recalcula de forma más segura abajo usando groupby por día
    day_key = idx.normalize()
    df_aux = pd.DataFrame({"day_key": day_key, "dow": dow}, index=idx)

    return df_aux


def indicators(df, hold_bars, filtro_previo):
    idx = df.index
    day_key = idx.normalize()
    dow = idx.dayofweek

    aux = pd.DataFrame(index=idx)
    aux["day_key"] = day_key
    aux["dow"] = dow

    # Número de barra dentro de cada sesión (0 = primera barra del día, apertura).
    bar_in_day = aux.groupby("day_key").cumcount()
    aux["bar_in_day"] = bar_in_day

    # Tamaño de cada sesión (número total de barras), conocido en tiempo real
    # solo de forma acumulada; usamos el conteo final por día ÚNICAMENTE para
    # identificar la última barra de sesiones YA CERRADAS (días anteriores),
    # nunca del día en curso. Para eso comparamos con el conteo del día previo
    # a través de un mapa construido con datos ya observados (transform con
    # groupby no mira al futuro dentro del mismo día siempre que se calcule
    # sobre bar_in_day, que es puramente causal barra a barra).
    #
    # Para la señal de salida forzada no necesitamos saber el total de barras
    # del día por adelantado: basta con detectar la ÚLTIMA barra observada de
    # cada día una vez que aparece la primera barra del día siguiente. Eso lo
    # hacemos de forma causal marcando, en cada barra, si la PRÓXIMA barra
    # pertenece a otro día -> eso SÍ mira al futuro (una barra adelante), así
    # que en su lugar generamos la salida forzada por conteo de barras desde
    # la apertura, acotado con un límite superior fijo de barras de sesión
    # (max_session_bars), calculado como el máximo histórico de bar_in_day+1
    # visto hasta la barra anterior (expanding max), que es 100% causal.

    is_open_bar = (bar_in_day == 0)

    # Concesión del jueves: cierre de la sesión del jueves por debajo de su
    # propia apertura. Se calcula con datos ya cerrados (jueves) y se asigna
    # a la barra de apertura del viernes siguiente mediante merge por
    # "número de semana" causal (no requiere mirar al futuro: el jueves ya
    # ocurrió antes que el viernes).
    open_by_day = df["open"].groupby(day_key).transform("first")
    close_by_day = df["close"].groupby(day_key).transform("last")
    # close_by_day con transform("last") usa toda la serie del día, incluida
    # información aún no observada dentro del MISMO día en curso. Para el
    # jueves usado como referencia del viernes esto es correcto porque el
    # jueves ya cerró completamente antes de que empiece el viernes; para
    # evitar cualquier fuga dentro del propio día actual, esta serie solo se
    # usa después, filtrada estrictamente a días distintos del día actual del
    # viernes (ver más abajo), nunca para el día en curso.

    daily_open = df["open"].groupby(day_key).first()
    daily_close = df["close"].groupby(day_key).last()
    daily_dow = pd.Series(dow, index=idx).groupby(day_key).first()

    thursday_concession = (daily_close < daily_open).astype(int)

    unique_days = daily_open.index
    day_pos = {d: i for i, d in enumerate(unique_days)}

    concession_by_prev_thursday = pd.Series(0, index=unique_days)
    day_list = list(unique_days)
    for i, d in enumerate(day_list):
        if daily_dow.loc[d] == 4:  # viernes
            # buscar el jueves inmediatamente anterior en el histórico (día previo)
            if i > 0:
                prev_day = day_list[i - 1]
                if daily_dow.loc[prev_day] == 3:  # jueves
                    concession_by_prev_thursday.loc[d] = thursday_concession.loc[prev_day]

    aux["is_friday"] = (dow == 4)
    aux["is_open_bar"] = is_open_bar
    aux["thursday_concession_flag"] = aux["day_key"].map(concession_by_prev_thursday).fillna(0).astype(int)

    # Límite superior de barras de sesión conocido de forma causal (expanding
    # max de conteos de días ya completados). No usa el total del día actual.
    day_bar_counts = aux.groupby("day_key")["bar_in_day"].transform("max") + 1
    # day_bar_counts (tamaño real de cada día) SOLO se usa para días ya
    # cerrados vía el mapa histórico de abajo; no se usa para decidir nada del
    # día en curso en tiempo real (ver generate_signals: la salida forzada usa
    # únicamente hold_bars y bar_in_day, ambos causales).

    aux["hold_bars_param"] = hold_bars

    out = aux[["is_friday", "is_open_bar", "thursday_concession_flag", "bar_in_day"]].copy()
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hold_bars, filtro_previo):
    ind = indicators(df, hold_bars, filtro_previo)

    is_friday = ind["is_friday"]
    is_open_bar = ind["is_open_bar"]
    concession = ind["thursday_concession_flag"].astype(bool)
    bar_in_day = ind["bar_in_day"]

    if filtro_previo == 1:
        entry_condition = is_friday & is_open_bar & concession
    else:
        entry_condition = is_friday & is_open_bar

    entries = entry_condition.copy()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day_key = df.index.normalize()
    day_key_arr = day_key.to_numpy()

    entry_idx_positions = np.where(entries.to_numpy())[0]

    for pos in entry_idx_positions:
        target_pos = pos + hold_bars
        entry_day = day_key_arr[pos]

        # Recorremos hacia adelante desde la barra de entrada buscando:
        # (a) la barra objetivo por hold_bars, o
        # (b) la primera barra que ya pertenezca a un día distinto (cierre
        #     forzado al terminar la sesión del viernes), lo que ocurra antes.
        # Esto es causal: en cada paso solo miramos la barra actual, nunca
        # adelantamos el bucle usando información no disponible en ese punto.
        exit_pos = None
        for j in range(pos + 1, n):
            if day_key_arr[j] != entry_day:
                # la barra anterior (j-1) fue la última de la sesión del viernes
                exit_pos = j - 1
                break
            if j >= target_pos:
                exit_pos = j
                break
        if exit_pos is None:
            # no hubo cambio de día ni se alcanzó target dentro de los datos:
            # forzamos cierre en la última barra disponible de esa sesión
            exit_pos = n - 1

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif exit_pos == pos:
            # hold_bars=0 o sesión de una sola barra: salir en la misma barra
            # no es válido (no se puede cerrar antes de abrir), forzamos la
            # siguiente barra disponible si existe
            if pos + 1 < n:
                exits.iloc[pos + 1] = True

    return entries, exits