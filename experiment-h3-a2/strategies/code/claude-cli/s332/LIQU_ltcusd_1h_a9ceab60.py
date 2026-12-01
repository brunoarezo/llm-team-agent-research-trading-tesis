import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 23, "int"),
    "hora_salida": (0, 9, "int"),
    "vol_lookback": (6, 48, "int"),
    "vol_ref": (100, 400, "int"),
    "max_hold": (48, 96, "int"),
}


def indicators(df, hora_entrada, hora_salida, vol_lookback, vol_ref, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    vol_median_ref = realized_vol.rolling(vol_ref, min_periods=max(vol_ref // 2, vol_lookback)).median()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["dow"] = dow
    out["hour"] = hour
    out["vol_below_median"] = (realized_vol < vol_median_ref).astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, vol_lookback, vol_ref, max_hold):
    ind = indicators(df, hora_entrada, hora_salida, vol_lookback, vol_ref, max_hold)

    idx = df.index
    dow = ind["dow"]
    hour = ind["hour"]

    # Entrada: última barra del viernes con hora == hora_entrada, condicionada
    # a volatilidad realizada por debajo de su mediana de referencia.
    is_friday_entry_hour = (dow == 4) & (hour == hora_entrada)
    vol_ok = ind["realized_vol"] < ind["vol_median_ref"]
    vol_ok = vol_ok.fillna(False)

    entries = (is_friday_entry_hour & vol_ok).fillna(False)

    # Salida programada: barra del lunes con hora == hora_salida.
    scheduled_exit = (dow == 0) & (hour == hora_salida)
    scheduled_exit = scheduled_exit.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    scheduled_exit_arr = scheduled_exit.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1

        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0
            # la entrada y la salida no pueden coexistir en la misma barra
            continue

        if in_position:
            forced = bars_since_entry >= max_hold
            if scheduled_exit_arr[i] or forced:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)
    # Evitar que una barra sea entrada y salida simultáneamente.
    entries = entries & ~exits

    return entries, exits