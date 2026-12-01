import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_pct": (0.1, 0.6, "float"),
    "hold_bars": (1, 6, "int"),
    "target_pct": (0.1, 0.8, "float"),
}


def indicators(df, drop_pct, hold_bars, target_pct):
    hour = df.index.hour
    day = df.index.normalize()

    # Precio de referencia "pre": último cierre de la barra de 09:00 NY
    # (hora de broker 15:00) de la misma jornada. Se propaga hacia adelante
    # SOLO dentro del mismo día de broker (ffill intradía), de modo que para
    # las barras anteriores a esa hora el valor es NaN (desconocido) y nunca
    # se usa información futura.
    close_at_15 = df["close"].where(hour == 15)
    pre = close_at_15.groupby(day).ffill()

    drop_from_pre_pct = (df["close"] / pre - 1.0) * 100.0

    third = df["low"] + (df["high"] - df["low"]) / 3.0
    range_position = df["close"] - third

    out = pd.DataFrame(
        {
            "pre": pre,
            "drop_from_pre_pct": drop_from_pre_pct,
            "range_position": range_position,
            "broker_hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, hold_bars, target_pct):
    ind = indicators(df, drop_pct, hold_bars, target_pct)

    hours = df.index.hour.to_numpy()
    close = df["close"].to_numpy(dtype=float)
    pre = ind["pre"].to_numpy(dtype=float)
    range_position = ind["range_position"].to_numpy(dtype=float)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    bars_since = 0

    for i in range(n):
        h = hours[i]

        # La barra de las 00:00 nunca se evalúa, ni para entrar ni para salir.
        if h == 0:
            continue

        if in_pos:
            bars_since += 1

            cond_target = close[i] >= entry_price * (1.0 + target_pct / 100.0)
            cond_hold = bars_since >= hold_bars
            cond_session_end = (h == 22)

            if cond_target or cond_hold or cond_session_end:
                exits_arr[i] = True
                in_pos = False
        else:
            if h == 17 and not np.isnan(pre[i]):
                drop_ok = (close[i] / pre[i] - 1.0) <= -drop_pct / 100.0
                absorption_ok = range_position[i] > 0.0

                if drop_ok and absorption_ok:
                    entries_arr[i] = True
                    in_pos = True
                    entry_price = close[i]
                    bars_since = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits