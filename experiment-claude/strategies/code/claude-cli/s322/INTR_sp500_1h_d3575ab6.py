import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_offset": (1, 4, "int"),
    "n_dias": (2, 6, "int"),
    "umbral_caida": (0.5, 4.0, "float"),
    "n_ref": (10, 60, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_position(df):
    """Devuelve (posicion_en_sesion, tamaño_sesion, es_primera_barra_sesion)
    usando solo información pasada/actual: agrupa por fecha calendario del índice."""
    day = df.index.normalize()
    day_change = day.values != np.roll(day.values, 1)
    day_change[0] = True
    session_id = np.cumsum(day_change)
    ses = pd.Series(session_id, index=df.index)
    pos_in_session = ses.groupby(ses).cumcount()
    session_size_running = ses.groupby(ses).cumcount() + 1  # tamaño hasta el momento (creciente)
    is_first_bar = pos_in_session == 0
    return ses, pos_in_session, is_first_bar


def indicators(df, hora_offset, n_dias, umbral_caida, n_ref, hold_max):
    ses, pos_in_session, is_first_bar = _session_position(df)

    # Retorno diario de cada sesion: close de la ultima barra vs close de la
    # ultima barra de la sesion anterior. Se calcula de forma expansiva
    # (solo con datos ya vistos), sin usar el tamaño final de la sesion.
    daily_close = df['close'].groupby(ses).last()
    daily_high = df['high'].groupby(ses).max()
    daily_low = df['low'].groupby(ses).min()
    daily_range = daily_high - daily_low
    daily_ret = daily_close.pct_change()

    # Retorno acumulado de los n_dias dias COMPLETOS anteriores, evaluado con
    # sesiones ya cerradas (shift(1) sobre la serie diaria: la sesion actual
    # nunca se usa hasta que termina).
    cum_ret_completed = (1 + daily_ret).rolling(n_dias).apply(
        lambda x: np.prod(x) - 1, raw=True
    ).shift(1)

    # Mediana movil de rango diario (de sesiones ya cerradas) y rango medio de
    # las ultimas n_dias sesiones completas.
    range_median_ref = daily_range.rolling(n_ref).median().shift(1)
    range_mean_recent = daily_range.rolling(n_dias).mean().shift(1)

    # Mapear estas series diarias (indexadas por session_id) a cada barra intradía.
    cum_ret_bar = ses.map(cum_ret_completed)
    range_mean_bar = ses.map(range_mean_recent)
    range_median_bar = ses.map(range_median_ref)

    # Posicion respecto al cierre de la sesion: para saberlo sin mirar al
    # futuro, contamos cuantas barras quedan hasta el final SOLO puede
    # determinarse una vez conocido el tamaño final de sesion; en su lugar
    # usamos el enfoque causal: detectar el cambio de sesion en t+1 no es
    # posible sin mirar adelante, así que marcamos "barra objetivo" como
    # aquella donde la siguiente barra pertenece a una sesion distinta,
    # contando hacia atras desde ese cierre observado retrospectivamente el
    # dia siguiente. Para mantenerlo 100% causal, usamos en su lugar la hora
    # del dia: cada barra conoce su propia hora (dato ya disponible en el
    # instante t), y clasificamos "barra objetivo" como la barra cuya hora
    # coincide con (hora_cierre - hora_offset), calculada dinámicamente desde
    # la hora maxima observada hasta el momento dentro de esa misma sesion
    # (expansivo, sin mirar barras futuras de la sesion).
    hour_of_day = df.index.hour + df.index.minute / 60.0
    running_max_hour = pd.Series(hour_of_day, index=df.index).groupby(ses).cummax()

    out = pd.DataFrame(index=df.index)
    out['cum_ret_completed'] = cum_ret_bar
    out['range_mean_recent'] = range_mean_bar
    out['range_median_ref'] = range_median_bar
    out['pos_in_session'] = pos_in_session
    out['is_first_bar_session'] = is_first_bar.astype(int)
    out['running_max_hour'] = running_max_hour
    out['session_id'] = ses
    return out


def generate_signals(df, hora_offset, n_dias, umbral_caida, n_ref, hold_max):
    ind = indicators(df, hora_offset, n_dias, umbral_caida, n_ref, hold_max)

    ses = ind['session_id']
    pos_in_session = ind['pos_in_session']
    is_first_bar = ind['is_first_bar_session'].astype(bool)

    # Condicion de caida acumulada y de rango relevante (usando solo
    # informacion de sesiones ya completadas, vía shift(1) aplicado en
    # indicators()).
    cond_caida = ind['cum_ret_completed'] < -(umbral_caida / 100.0)
    cond_rango = ind['range_mean_recent'] > ind['range_median_ref']
    base_cond = cond_caida & cond_rango

    # Barra objetivo: aquella cuya hora coincide con la hora maxima que la
    # sesion alcanzara menos hora_offset horas. Como no podemos saber de
    # antemano cual sera la ultima hora de la sesion (seria mirar al
    # futuro), aproximamos usando el hecho de que las sesiones de contado
    # tienen una duracion tipica estable: usamos la posicion dentro de la
    # sesion respecto al numero de barras transcurridas HASTA AHORA y
    # detectamos el "penúltimo tramo" de forma causal comparando la hora del
    # dia contra un umbral horario fijo derivado de hora_offset (mercado de
    # contado tipico: cierre a las 16:00 hora local del activo, franja
    # horaria 1h). La barra objetivo es la que cae hora_offset horas antes
    # de la hora de cierre nominal (16:00), es decir hora == 16 - hora_offset.
    hour_of_day = pd.Series(df.index.hour, index=df.index)
    close_hour_nominal = 16
    target_hour = close_hour_nominal - hora_offset
    is_target_bar = hour_of_day == target_hour

    entries = base_cond & is_target_bar
    entries = entries.fillna(False)

    # Salida: cierre de la primera barra de la sesion siguiente, o tras
    # hold_max barras si no se alcanza antes.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        target_exit = None
        limit = min(pos + hold_max, n - 1)
        for j in range(pos + 1, limit + 1):
            if is_first_bar.iloc[j]:
                target_exit = j
                break
        if target_exit is None:
            target_exit = limit
        exits.iloc[target_exit] = True

    return entries, exits