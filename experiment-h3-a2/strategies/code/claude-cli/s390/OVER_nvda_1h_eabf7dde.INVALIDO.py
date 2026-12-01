import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_floor": (-0.05, -0.005, "float"),
    "ma_win": (5, 60, "int"),
    "session_bars": (4, 14, "int"),
}


def _session_position(df, session_bars):
    # Posicion (0-indexada) de cada barra dentro de su sesion, asumiendo
    # sesiones de `session_bars` barras consecutivas sin huecos de datos.
    n = len(df)
    pos = np.arange(n) % session_bars
    return pd.Series(pos, index=df.index)


def indicators(df, ret_floor, ma_win, session_bars):
    close = df["close"]

    pos_in_session = _session_position(df, session_bars)
    is_last_bar = pos_in_session == (session_bars - 1)

    # Retorno de la sesion en curso ya materializado hasta la barra anterior
    # (desde el cierre de la barra 0 de la sesion hasta el cierre de la barra
    # previa a la actual), usando solo datos pasados.
    bars_since_session_open = pos_in_session
    session_open_close = close.shift(bars_since_session_open.where(bars_since_session_open > 0, np.nan))
    # Enfoque robusto sin shift variable: usamos el cierre de n barras atras
    # donde n = pos_in_session, calculado barra a barra.
    session_open_close = pd.Series(index=df.index, dtype=float)
    close_vals = close.values
    pos_vals = pos_in_session.values
    out = np.full(len(df), np.nan)
    for i in range(len(df)):
        p = pos_vals[i]
        if p > 0 and i - p >= 0:
            out[i] = close_vals[i - p]
    session_open_close = pd.Series(out, index=df.index)

    ret_so_far = (close.shift(1) - session_open_close) / session_open_close

    ma = close.rolling(ma_win, min_periods=ma_win).mean()
    prev_close_above_ma = close.shift(1) > ma.shift(1)

    ind = pd.DataFrame(
        {
            "pos_in_session": pos_in_session,
            "is_last_bar": is_last_bar.astype(float),
            "ret_so_far": ret_so_far,
            "ma": ma,
            "prev_close_above_ma": prev_close_above_ma.astype(float),
        },
        index=df.index,
    )
    return ind


def generate_signals(df, ret_floor, ma_win, session_bars):
    ind = indicators(df, ret_floor, ma_win, session_bars)

    is_last_bar = ind["is_last_bar"] == 1.0
    ret_ok = ind["ret_so_far"] >= ret_floor
    ma_ok = ind["prev_close_above_ma"] == 1.0

    entries = (is_last_bar & ret_ok & ma_ok).fillna(False)

    # Salida: la barra siguiente a cualquier entrada (primera barra de la
    # siguiente sesion), un unico overnight de tenencia.
    exits = entries.shift(1).fillna(False)

    entries = entries & ~exits

    return entries, exits