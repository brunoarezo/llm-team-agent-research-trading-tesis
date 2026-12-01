import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (6, 11, "int"),
    "session_len": (5, 15, "int"),
    "ret_umbral": (0.2, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}

_ATR_N = 14  # periodo fijo del ATR, no es parametro libre


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_cierre, hora_apertura, session_len, ret_umbral, stop_atr):
    close = df["close"]
    atr = _atr(df, _ATR_N)

    # Retorno (en precio) de la sesion europea que acaba de cerrar, ya materializado.
    session_move = close - close.shift(session_len)
    session_threshold = -ret_umbral * atr

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = hour == hora_cierre
    is_open_bar = hour == hora_apertura

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_move"] = session_move
    out["session_threshold"] = session_threshold
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    out["stop_distance"] = stop_atr * atr
    return out


def generate_signals(df, hora_cierre, hora_apertura, session_len, ret_umbral, stop_atr):
    ind = indicators(df, hora_cierre, hora_apertura, session_len, ret_umbral, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    session_move = ind["session_move"].to_numpy()
    session_threshold = ind["session_threshold"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()
    is_open_bar = ind["is_open_bar"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            # Stop: la barra siguiente ya cerrada rompe a la baja el nivel de proteccion.
            if low[i] <= stop_level:
                exits_arr[i] = True
                in_position = False
                continue
            # Salida programada: primera hora de contado del dia siguiente.
            if is_open_bar[i]:
                exits_arr[i] = True
                in_position = False
                continue
        else:
            if (
                is_close_bar[i]
                and not np.isnan(atr[i])
                and not np.isnan(session_move[i])
                and session_move[i] < session_threshold[i]
            ):
                entries_arr[i] = True
                in_position = True
                stop_level = close[i] - stop_atr * atr[i]

    entries.iloc[:] = entries_arr
    exits.iloc[:] = exits_arr
    return entries, exits