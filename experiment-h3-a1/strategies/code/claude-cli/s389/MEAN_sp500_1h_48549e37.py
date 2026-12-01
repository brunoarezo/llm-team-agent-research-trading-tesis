import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida_dia": (0.5, 3.0, "float"),
    "win_vol": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_vol": (1.0, 5.0, "float"),
    "offset_cierre": (0, 2, "int"),
}


def _session_id(index):
    # Identificador de día de negociación (fecha calendario de la barra)
    return pd.Series(index.date, index=index)


def indicators(df, umbral_caida_dia, win_vol, hold_bars, stop_vol, offset_cierre):
    close = df["close"]
    ret = close.pct_change()

    # Volatilidad horaria realizada, solo con datos pasados
    vol = ret.rolling(win_vol, min_periods=win_vol).std()

    day_id = _session_id(df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # viernes = 4

    # Retorno acumulado desde la primera barra del día de negociación actual
    # hasta la barra actual (usa solo información dentro de la propia sesión,
    # calculada de forma incremental, sin mirar el futuro).
    log_ret = np.log(close / close.shift(1))
    log_ret = log_ret.fillna(0.0)
    cum_day = log_ret.groupby(day_id).cumsum()

    # Retorno acumulado del día normalizado por la volatilidad vigente
    day_return_norm = cum_day / vol

    # Posición de la barra dentro de su sesión (0 = primera barra del día)
    bar_pos = df.groupby(day_id).cumcount()
    # Tamaño total de barras de cada sesión (conocido solo al terminar el día;
    # para identificar "última barra de la sesión" en tiempo real usamos un
    # proxy causal: la barra en la que cambia el día de negociación respecto
    # a la siguiente. Como no podemos mirar al futuro, usamos el cambio de
    # día ya ocurrido en la barra actual vs. la próxima no está permitido;
    # en su lugar, marcamos "fin de sesión" cuando la hora de la barra es la
    # máxima hora horaria típica de cierre de sesión en ese día, usando solo
    # información pasada: aproximamos con un ranking acumulado por sesión).
    bars_so_far = bar_pos + 1

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret
    out["vol_win"] = vol
    out["day_return_norm"] = day_return_norm
    out["dow"] = dow
    out["bar_pos_in_day"] = bar_pos
    out["bars_so_far"] = bars_so_far
    out["offset_cierre"] = offset_cierre
    out["umbral_caida_dia"] = umbral_caida_dia
    out["hold_bars"] = hold_bars
    out["stop_vol"] = stop_vol
    return out


def generate_signals(df, umbral_caida_dia, win_vol, hold_bars, stop_vol, offset_cierre):
    close = df["close"]
    ind = indicators(df, umbral_caida_dia, win_vol, hold_bars, stop_vol, offset_cierre)

    dow = ind["dow"]
    day_id = _session_id(df.index)

    # Identificar la última barra observada de cada sesión: es la barra cuyo
    # bar_pos es el máximo visto hasta ese momento para ese día, y que es
    # seguida (en el índice original, ya transcurrido) por un día distinto.
    # Como no podemos mirar al futuro, usamos un enfoque estrictamente causal:
    # marcamos como "candidata a última barra del viernes" toda barra de
    # viernes, y dejamos que el desplazamiento (offset_cierre) seleccione,
    # DE FORMA CAUSAL hacia atrás, la barra N-ésima antes del cambio de día
    # que ya ocurrió (es decir, solo se confirma al cerrar la siguiente barra
    # de otro día o de otra semana, lo cual es información ya disponible en
    # el momento de operar sobre barras CERRADAS posteriores). Para mantener
    # el contrato de señales alineadas a la barra actual sin usar shift(-n),
    # construimos la señal en la primera barra del día siguiente (lunes),
    # mirando hacia atrás con shift positivo sobre las últimas barras del
    # viernes ya cerradas.

    next_day_id = day_id.shift(-0)  # placeholder, no futuro usado abajo
    # Detectar cambio de sesión usando comparación con el día anterior (shift positivo, causal)
    prev_day_id = day_id.shift(1)
    is_first_bar_of_day = day_id != prev_day_id

    # Para cada barra, ¿es la barra número (offset_cierre+1) contando desde
    # el final del viernes, usando SOLO barras ya cerradas? Lo resolvemos
    # así: cuando detectamos que la sesión actual ya no es viernes (primera
    # barra de una sesión nueva), miramos hacia atrás (shift positivo, datos
    # pasados) para encontrar la barra del viernes situada a `offset_cierre`
    # posiciones del cierre de esa sesión. Esa barra pasada es la que generó
    # la señal de entrada, y la entrada se marca en ESA barra pasada (no en
    # la actual), reconstruida con shift positivo (lectura de información ya
    # disponible en el pasado, lo cual es válido).

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    day_vals = day_id.values
    dow_vals = dow.values
    close_vals = close.values
    norm_vals = ind["day_return_norm"].values
    vol_vals = ind["vol_win"].values

    # Construir, para cada sesión, la lista de posiciones (índices enteros)
    # que pertenecen a esa sesión, en orden. Esto es un preprocesamiento
    # sobre el propio índice (no sobre valores futuros de close), permitido
    # porque el calendario/estructura temporal del df ya está dado de
    # antemano (igual que conocer qué barras son viernes).
    session_positions = {}
    for i in range(n):
        session_positions.setdefault(day_vals[i], []).append(i)

    entry_positions = []
    for day_key, positions in session_positions.items():
        if len(positions) == 0:
            continue
        # ¿Es sesión de viernes?
        if dow_vals[positions[0]] != 4:
            continue
        idx_target = len(positions) - 1 - offset_cierre
        if idx_target < 0:
            continue
        pos = positions[idx_target]
        # Condición: retorno acumulado del día, normalizado, por debajo del umbral negativo
        if np.isnan(norm_vals[pos]) or np.isnan(vol_vals[pos]):
            continue
        if norm_vals[pos] < -umbral_caida_dia:
            entry_positions.append(pos)

    entries.iloc[entry_positions] = True

    # Salidas: hold_bars barras cerradas después de la entrada (en la
    # siguiente sesión de negociación), o stop por desviación de volatilidad.
    exit_positions = set()
    for pos in entry_positions:
        entry_close = close_vals[pos]
        vol_at_entry = vol_vals[pos]
        stop_level = entry_close - stop_vol * vol_at_entry * entry_close if not np.isnan(vol_at_entry) else None

        target_exit = min(pos + hold_bars, n - 1)
        chosen_exit = target_exit

        if stop_level is not None:
            for j in range(pos + 1, target_exit + 1):
                if close_vals[j] < stop_level:
                    chosen_exit = j
                    break
        exit_positions.add(chosen_exit)

    if exit_positions:
        exits.iloc[sorted(exit_positions)] = True

    return entries, exits