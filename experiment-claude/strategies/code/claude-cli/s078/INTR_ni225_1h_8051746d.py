import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_n": (10, 60, "int"),
    "umbral_g": (0.1, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, norm_n, umbral_g, hold_bars):
    idx = df.index

    # Fecha calendario de cada barra (conocida de antemano, no depende de precios futuros)
    session_date = pd.Series(idx.normalize(), index=idx)

    # Inicio de sesion: la fecha cambia respecto a la barra anterior (comparacion solo con el pasado)
    new_session = session_date.ne(session_date.shift(1))
    new_session.iloc[0] = True
    session_id = new_session.cumsum()

    # Posicion de la barra dentro de su sesion (contador acumulado, causal)
    bar_in_session = df.groupby(session_id).cumcount()
    is_session_start = bar_in_session == 0

    # Desplazamiento (gap) entre el open actual y el close de la barra anterior
    prev_close = df["close"].shift(1)
    gap = np.log(df["open"]) - np.log(prev_close)

    # Gap "de sesion" solo definido en la primera barra de cada sesion
    session_gap = gap.where(is_session_start)

    # Una observacion por sesion (el unico valor no nulo del grupo es el de su primera barra)
    ses_gap = session_gap.groupby(session_id).first()

    # Desviacion tipica de los gaps de las ultimas norm_n sesiones, excluyendo la sesion actual
    min_p = max(3, norm_n // 3)
    ses_std = ses_gap.rolling(norm_n, min_periods=min_p).std()
    ses_std_prev = ses_std.shift(1)  # desplazamiento hacia adelante en el tiempo (retardo), no futuro

    # Se traslada el valor (ya conocido al empezar la sesion) a todas las barras de esa sesion
    gap_std_prev = session_id.map(ses_std_prev)

    gap_norm = gap / gap_std_prev
    gap_norm = gap_norm.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["session_id"] = session_id
    out["bar_in_session"] = bar_in_session
    out["is_session_start"] = is_session_start.astype(float)
    out["gap_std_prev"] = gap_std_prev
    out["gap_norm"] = gap_norm
    return out


def generate_signals(df, norm_n, umbral_g, hold_bars):
    ind = indicators(df, norm_n, umbral_g, hold_bars)

    is_session_start = ind["bar_in_session"] == 0
    gap_norm = ind["gap_norm"]

    entries = (
        is_session_start
        & gap_norm.notna()
        & (gap_norm > 0)
        & (gap_norm > umbral_g)
    )

    # Salida programada hold_bars barras despues de la entrada (misma sesion, ya que
    # bar_in_session se reinicia a 0 en cada nueva sesion antes de alcanzar ese valor
    # cuando hold_bars es razonablemente pequeno frente a la duracion tipica de la sesion).
    timed_exit = ind["bar_in_session"] == hold_bars

    # Salvaguarda causal: al abrirse cualquier nueva sesion se fuerza el cierre de una
    # posicion que pudiera seguir abierta de la sesion anterior. Se determina unicamente
    # comparando la fecha de la barra actual con la de la barra previa (informacion ya
    # observada), nunca con barras futuras.
    forced_session_close = is_session_start

    exits = timed_exit | forced_session_close

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits