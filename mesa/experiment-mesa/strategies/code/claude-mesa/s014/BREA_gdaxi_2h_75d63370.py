import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (32, 150, "int"),
    "p_hi": (2, 5, "int"),
    "u_out": (0.15, 0.35, "float"),
}


def _broker_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, n, p_hi, u_out):
    high = df["high"]
    close = df["close"]

    p_hi_int = int(round(p_hi))
    m = int(round(n / 2))
    if m < 1:
        m = 1

    # Nivel: p_hi-esimo valor mas alto de high[t-n..t-1], sin incluir t.
    # rolling(window=n) sobre high.shift(1) da la ventana [t-n .. t-1].
    def nth_highest(arr):
        if np.isnan(arr).any():
            return np.nan
        k = len(arr) - p_hi_int
        if k < 0:
            k = 0
        sorted_arr = np.sort(arr)
        return sorted_arr[k]

    shifted_high = high.shift(1)
    level_hi = shifted_high.rolling(window=n, min_periods=n).apply(nth_highest, raw=True)

    # Cuantil de salida sobre close[t-m .. t-1]
    shifted_close = close.shift(1)
    exit_q = shifted_close.rolling(window=m, min_periods=m).quantile(u_out)

    broker_hour = _broker_hour(df)

    out = pd.DataFrame(index=df.index)
    out["level_hi"] = level_hi
    out["exit_q"] = exit_q
    out["broker_hour"] = broker_hour
    out["close"] = close
    return out


def generate_signals(df, n, p_hi, u_out):
    ind = indicators(df, n, p_hi, u_out)

    close = df["close"]
    level_hi = ind["level_hi"]
    exit_q = ind["exit_q"]
    broker_hour = ind["broker_hour"]

    allowed_hours = {10, 12, 14, 16, 18}
    session_ok = broker_hour.isin(allowed_hours)

    raw_entry = (close > level_hi) & session_ok & level_hi.notna()

    cycle_budget = 5 * n

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    exit_q_vals = exit_q.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida se cumplio en barra 00:00, aplazada a la siguiente

    for t in range(n_bars):
        if pending_exit:
            exits[t] = True
            in_position = False
            pending_exit = False
            entry_idx = -1
            # tras cerrar, en esta misma barra no reabrimos (plano requerido antes de evaluar entrada nueva)
            continue

        if in_position:
            exit_cond = False
            if not np.isnan(exit_q_vals[t]) and close_vals[t] < exit_q_vals[t]:
                exit_cond = True
            if (t - entry_idx) >= cycle_budget:
                exit_cond = True

            if exit_cond:
                # la salida no esta restringida por sesion; se ejecuta siempre al cierre,
                # salvo que la barra sea la de las 00:00 del broker, que no se puede operar
                if broker_hour.iloc[t] == 0:
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
        else:
            if raw_entry_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits