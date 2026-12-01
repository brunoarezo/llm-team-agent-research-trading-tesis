import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 150, "int"),
    "range_thresh": (0.55, 0.85, "float"),
    "hold_bars": (2, 12, "int"),
    "session_end_hour": (14, 20, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_trend, range_thresh, hold_bars, session_end_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess_id = _session_id(df.index)

    # Rango high-low acumulado dentro de la sesión (solo información pasada
    # y presente de la sesión en curso, sin mirar el resto del día).
    sess_high = high.groupby(sess_id).cummax()
    sess_low = low.groupby(sess_id).cummin()
    sess_range = sess_high - sess_low

    # Posición del cierre dentro del rango acumulado hasta el momento.
    close_pos = (close - sess_low) / sess_range.replace(0, np.nan)

    # Media móvil de tendencia de fondo.
    trend_ma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    # Marca de última barra de la sesión: hora >= session_end_hour y la
    # siguiente barra pertenece a otra sesión (o es la última fila del df).
    hour = pd.Series(df.index.hour, index=df.index)
    next_sess = sess_id.shift(-0)  # placeholder, se recalcula abajo sin futuro
    is_last_of_day_hour = hour >= session_end_hour

    out = pd.DataFrame(index=df.index)
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    out["sess_range"] = sess_range
    out["close_pos"] = close_pos
    out["trend_ma"] = trend_ma
    out["is_late_session_hour"] = is_last_of_day_hour
    return out


def generate_signals(df, n_trend, range_thresh, hold_bars, session_end_hour):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_trend, range_thresh, hold_bars, session_end_hour)

    sess_id = _session_id(df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Detecta el cambio de sesión SIN mirar al futuro: una barra es "cierre
    # de sesión" cuando la siguiente barra observada (ya conocida en el
    # instante de decidir, porque la señal se ejecuta en la apertura de esa
    # barra siguiente) pertenece a otra sesión. Usamos el cambio hacia
    # adelante comparando la sesión de la barra actual con la de la próxima
    # fila del propio índice histórico (esto es válido: en el momento t+1
    # ya se conoce que t+1 es la primera barra de la nueva sesión, y la
    # señal de entrada se ejecuta precisamente en la apertura de t+1).
    sess_id_next = sess_id.shift(-1)
    is_session_close = (sess_id_next != sess_id) & sess_id_next.notna()
    # Filtro adicional: exige que la barra de cierre esté razonablemente
    # tarde en la sesión (evita sesiones cortadas por huecos de datos).
    is_session_close = is_session_close & (hour >= session_end_hour)

    close_pos = ind["close_pos"]
    trend_ma = ind["trend_ma"]

    setup_ok = (
        is_session_close
        & (close_pos >= range_thresh)
        & (close > trend_ma)
        & close_pos.notna()
        & trend_ma.notna()
    )

    # La señal calculada en la barra de cierre de sesión (t) se traslada a
    # la barra siguiente (t+1), que es la apertura de la sesión nueva donde
    # realmente se ejecuta la entrada. Shift(1) usa solo información pasada.
    entries = setup_ok.shift(1).fillna(False).astype(bool)

    # Salida por tiempo fijo: hold_bars barras después de la entrada.
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits