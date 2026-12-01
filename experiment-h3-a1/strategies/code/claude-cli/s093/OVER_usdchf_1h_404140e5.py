import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (16, 23, "int"),     # hora (0-23) que marca el cierre americano
    "hora_apertura": (3, 10, "int"),    # hora (0-23) que marca la apertura europea
    "session_len": (4, 16, "int"),      # barras de 1h que abarca la sesion americana
    "stop_atr": (1.0, 4.0, "float"),    # multiplo de ATR para el stop de proteccion
    "atr_n": (5, 30, "int"),            # periodo del ATR usado en el stop
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_cierre, hora_apertura, session_len, stop_atr, atr_n):
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    # retorno de la sesion americana ya cerrada, medido sobre barras cerradas
    session_ret = df["close"] - df["close"].shift(session_len)
    atr = _atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["session_ret"] = session_ret
    out["atr"] = atr
    # nivel de referencia para el stop, expresado en las mismas unidades de precio
    out["stop_distance"] = stop_atr * atr
    return out


def generate_signals(df, hora_cierre, hora_apertura, session_len, stop_atr, atr_n):
    ind = indicators(df, hora_cierre, hora_apertura, session_len, stop_atr, atr_n)

    hours = df.index.hour.to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    session_ret = ind["session_ret"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if in_position:
            # salida por stop: la minima de la barra perfora el nivel calculado en la entrada
            if not np.isnan(stop_level) and lows[i] <= stop_level:
                exits_arr[i] = True
                in_position = False
                continue
            # salida programada: apertura europea del dia siguiente
            if hours[i] == hora_apertura:
                exits_arr[i] = True
                in_position = False
                continue
        else:
            is_close_hour = hours[i] == hora_cierre
            has_data = not np.isnan(session_ret[i]) and not np.isnan(atr[i])
            session_negative = has_data and session_ret[i] < 0
            if is_close_hour and session_negative:
                entries_arr[i] = True
                in_position = True
                stop_level = closes[i] - stop_atr * atr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits