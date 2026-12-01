import numpy as np
import pandas as pd

# ============================================================================
# Prima overnight incondicional en NDX 2h con salida en la apertura
# ============================================================================
# Tesis: la prima overnight es una anomalia estructural (creadores de mercado
# y ETFs apalancados descargan inventario direccional antes del cierre de
# contado y lo recomponen al abrir). Se cobra TODAS las noches, sin filtro
# condicional sobre la sesion previa (un filtro asi iria contra la propia
# tesis: los dias "tranquilos" son los de MENOR hueco esperado, no de mayor
# prima). Unico grado de libertad real: cuanto se sostiene la posicion tras
# la reapertura.
#
# Deteccion de sesion SIN mirar al futuro:
#   - "primera barra de sesion" se detecta comparando la fecha de la barra
#     actual con la fecha de la barra ANTERIOR (shift(+1), estrictamente
#     pasado). Nunca se compara con la barra siguiente.
#   - a partir de ahi, "bar_in_session" es un cumcount causal (solo depende
#     de filas iguales o anteriores dentro de su sesion) que numera las
#     barras 0,1,2,... desde el inicio de cada sesion. NO se calcula el
#     tamano total de la sesion (eso exigiria conocer barras futuras) ni se
#     usa shift(-1)/shift(-n) en ningun punto.
#   - la barra de entrada se aproxima como la barra numero `bars_per_session`
#     (1-indexada) de la sesion, que es la ultima barra de contado tal como
#     esta parametrizado el numero de barras de 2h que tiene una sesion
#     normal. La salida es la barra numero `n_hold` de la sesion siguiente.
#   - la salida forzosa por barras transcurridas se calcula con un
#     forward-fill (ffill), que solo propaga informacion PASADA hacia
#     adelante -> nunca usa datos posteriores a la barra actual.
# ============================================================================

PARAM_SPACE = {
    "bars_per_session": (2, 7, "int"),   # nº de barras de 2h que se asume tiene la sesión de contado -> define qué barra es "la última"
    "n_hold": (1, 6, "int"),             # nº de barras de la sesión siguiente que se mantiene la posición antes de vender
    "hold_max": (3, 12, "int"),          # tope de barras desde la entrada tras el cual se fuerza la salida (festivos/huecos de datos)
}


def _bar_in_session(df):
    """
    Devuelve, para cada barra, su posición (0-indexada) dentro de su propia
    sesión de contado, calculada de forma puramente causal:
      - is_first_of_session(t) depende solo de fecha(t) y fecha(t-1) (pasado).
      - session_id(t) = cumsum(is_first_of_session) hasta t (pasado+actual).
      - bar_in_session(t) = cumcount dentro del grupo session_id hasta t
        (pasado+actual). Nunca se usa el tamaño final de la sesión.
    """
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)  # shift POSITIVO: mira hacia atrás, no hacia adelante
    is_first_of_session = dates.ne(prev_dates)
    if len(is_first_of_session) > 0:
        is_first_of_session.iloc[0] = True  # la primera barra del dataset es, por definición, inicio de sesión

    session_id = is_first_of_session.cumsum()
    bar_in_session = df.groupby(session_id).cumcount()  # cumcount es causal: solo cuenta filas hasta la actual
    return is_first_of_session, session_id, bar_in_session


def indicators(df, bars_per_session, n_hold, hold_max):
    is_first_of_session, session_id, bar_in_session = _bar_in_session(df)

    out = pd.DataFrame(index=df.index)
    out["is_first_of_session"] = is_first_of_session.astype(float)
    out["session_id"] = session_id.astype(float)
    out["bar_in_session"] = bar_in_session.astype(float)
    # distancia continua a la barra de entrada objetivo dentro de la sesión actual
    out["dist_to_entry_bar"] = (bars_per_session - 1) - out["bar_in_session"]
    # distancia continua a la barra de salida objetivo dentro de la sesión actual
    out["dist_to_exit_bar"] = (n_hold - 1) - out["bar_in_session"]
    out["hold_max_ref"] = float(hold_max)
    return out


def generate_signals(df, bars_per_session, n_hold, hold_max):
    ind = indicators(df, bars_per_session, n_hold, hold_max)
    bar_in_session = ind["bar_in_session"].astype(int)

    # --- ENTRADA ---
    # Se compra en el cierre de la barra que se asume última de la sesión de
    # contado (barra número bars_per_session, 1-indexada). Sin ninguna
    # condición adicional de precio/rango/volumen/calendario: todas las
    # jornadas hábiles.
    entries = (bar_in_session == (bars_per_session - 1))

    # --- SALIDA NORMAL ---
    # Se vende en el cierre de la barra número n_hold (1-indexada) de la
    # sesión siguiente, es decir cuando bar_in_session vuelve a 0..n_hold-1
    # tras haber reiniciado en la nueva sesión.
    exit_normal = (bar_in_session == (n_hold - 1))

    # --- SALIDA FORZOSA ---
    # Si han transcurrido hold_max barras desde la última entrada sin que la
    # salida normal haya disparado (festivos/huecos de datos), se fuerza la
    # venta. Se calcula con ffill, que únicamente propaga información PASADA
    # (el índice de la última entrada observada hasta el momento) hacia
    # delante: nunca consulta filas futuras.
    idx = np.arange(len(df))
    last_entry_idx = pd.Series(np.where(entries.values, idx, np.nan), index=df.index).ffill()
    bars_since_entry = idx - last_entry_idx.values
    has_open_entry = ~np.isnan(last_entry_idx.values)
    forced_exit = has_open_entry & (bars_since_entry >= hold_max)

    exits = exit_normal.values | forced_exit

    entries = pd.Series(entries.values, index=df.index).fillna(False).astype(bool)
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries, exits