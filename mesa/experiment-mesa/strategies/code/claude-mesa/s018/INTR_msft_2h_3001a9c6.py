import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z": (0.2, 1.4, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "tp_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, z, stop_atr, tp_atr):
    hour = df.index.hour

    tr = _true_range(df)
    atr40 = tr.rolling(window=40, min_periods=40).mean()

    close_prev = df["close"].shift(1)
    delta = df["close"] - close_prev

    threshold = z * atr40

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["atr40"] = atr40
    out["close_prev"] = close_prev
    out["delta"] = delta
    out["threshold"] = threshold
    out["is_entry_hour"] = (hour == 16)
    out["is_exit_hour"] = (hour == 22)
    return out


def generate_signals(df, z, stop_atr, tp_atr):
    ind = indicators(df, z, stop_atr, tp_atr)

    hour = ind["hour"]
    atr40 = ind["atr40"]
    delta = ind["delta"]
    threshold = ind["threshold"]
    is_entry_hour = ind["is_entry_hour"]
    is_exit_hour = ind["is_exit_hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Identificar sesion por fecha (dia)
    session_date = pd.Series(df.index.date, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_session = None

    close_vals = df["close"].values
    hour_vals = hour.values
    is_entry_hour_vals = is_entry_hour.values
    is_exit_hour_vals = is_exit_hour.values
    delta_vals = delta.values
    threshold_vals = threshold.values
    atr40_vals = atr40.values
    session_vals = session_date.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        cur_session = session_vals[i]

        if in_position:
            price = close_vals[i]
            atr_val = atr40_vals[i]
            stop_level = entry_price - stop_atr * atr_val if not np.isnan(atr_val) else np.nan
            tp_level = entry_price + tp_atr * atr_val if not np.isnan(atr_val) else np.nan

            exit_now = False

            # salida anticipada por stop o take profit
            if not np.isnan(stop_level) and price < stop_level:
                exit_now = True
            elif not np.isnan(tp_level) and price > tp_level:
                exit_now = True
            # salida de calendario: hora de broker 22 o fin de sesion
            elif is_exit_hour_vals[i]:
                exit_now = True
            elif cur_session != entry_session:
                # la sesion de entrada termino sin barra de hora 22 (cierre anticipado)
                # ya deberiamos haber cerrado en la ultima barra de esa sesion;
                # esto se maneja abajo al detectar el cambio de sesion en el paso anterior
                exit_now = False

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_session = None
                continue

            # Si cambiamos de sesion sin haber cerrado (no hubo barra hora 22),
            # cerrar en la ultima barra disponible de la sesion anterior:
            # detectamos esto comparando con la siguiente barra
            if i + 1 < n and session_vals[i + 1] != cur_session and cur_session == entry_session:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_session = None
                continue

        if not in_position:
            if is_entry_hour_vals[i]:
                d = delta_vals[i]
                th = threshold_vals[i]
                if not np.isnan(d) and not np.isnan(th) and d >= th:
                    entries_arr[i] = True
                    in_position = True
                    entry_price = close_vals[i]
                    entry_session = cur_session

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits