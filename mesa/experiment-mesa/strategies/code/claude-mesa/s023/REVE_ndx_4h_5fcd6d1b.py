import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Nasdaq 4h: suelo del tramo viejo retestado j veces sin perforarse,
# abandonado al alza, operado solo en las barras de broker {16, 20}
# (cierres de 13:00 y 17:00 hora de Nueva York, dentro de sesion de contado).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "m": (8, 30, "int"),     # tamano de la ventana (se fuerza par internamente)
    "j": (0, 4, "int"),      # retestos minimos exigidos en el tramo reciente
    "hold": (2, 10, "int"),  # barras maximas de tenencia (salida por tiempo)
}

# Constantes fijas del diseno (no son parametros libres: cambiarlas no forma
# parte de la optimizacion declarada en la idea).
_RETEST_BAND = 1.006        # banda de retesto: 0.6% sobre el suelo F
_HARD_CAP_BARS = 12         # tope duro de tenencia, por encima de la rejilla de hold
_TRADABLE_HOURS = (16, 20)  # horas de broker operables (13:00 y 17:00 NY)
_NON_TRADABLE_HOUR = 0      # barra de 00:00: nunca se opera, salidas se posponen


def _even_window(m):
    m = int(m)
    if m < 4:
        m = 4
    if m % 2 != 0:
        m -= 1
    return m


def indicators(df, m, j, hold):
    m = _even_window(m)
    half = m // 2

    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    # O = tramo viejo: indices [i-m, i-half-1]  -> shift(half+1).rolling(half)
    floor_old = low.shift(half + 1).rolling(half).min()

    # R = tramo reciente: indices [i-half, i-1] -> shift(1).rolling(half)
    min_recent_low = low.shift(1).rolling(half).min()
    max_recent_close = close.shift(1).rolling(half).max()

    # Conteo de retestos en R: barras con low <= F*1.006. El umbral F varia
    # por fila, asi que se calcula con un barrido explicito (sin mirar datos
    # futuros: para la fila i solo usa low[i-m : i-half], todo pasado).
    low_arr = low.to_numpy(dtype=float)
    floor_arr = floor_old.to_numpy(dtype=float)
    retest_count = np.full(n, np.nan)
    for i in range(m, n):
        f = floor_arr[i]
        if np.isnan(f):
            continue
        window = low_arr[i - half:i]
        retest_count[i] = np.sum(window <= f * _RETEST_BAND)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "floor_old": floor_old,
            "min_recent_low": min_recent_low,
            "max_recent_close": max_recent_close,
            "retest_count": pd.Series(retest_count, index=df.index),
            "hour": hour,
            "close": close,
            "open": open_,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, j, hold):
    m = _even_window(m)
    ind = indicators(df, m, j, hold)
    n = len(df)

    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    hour = ind["hour"].to_numpy()
    floor_old = ind["floor_old"].to_numpy(dtype=float)
    min_recent_low = ind["min_recent_low"].to_numpy(dtype=float)
    max_recent_close = ind["max_recent_close"].to_numpy(dtype=float)
    retest_count = ind["retest_count"].to_numpy(dtype=float)

    tradable = np.isin(hour, _TRADABLE_HOURS)

    cond1 = min_recent_low > floor_old
    cond2 = retest_count >= j
    cond3 = (close > max_recent_close) & (close > open_)
    cond4 = tradable

    raw_entry = cond1 & cond2 & cond3 & cond4
    raw_entry = np.nan_to_num(raw_entry.astype(float), nan=0.0).astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    floor_at_entry = np.nan
    pending_exit = False

    for i in range(n):
        if pending_exit:
            # Salida postergada de una barra de 00:00 hacia la barra de 04:00.
            exits[i] = True
            in_position = False
            entry_idx = -1
            pending_exit = False
        elif in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] < floor_at_entry:
                exit_now = True  # (b) invalidacion: el suelo cedio
            elif bars_held >= hold:
                exit_now = True  # (a) salida por tiempo
            elif bars_held >= _HARD_CAP_BARS:
                exit_now = True  # (c) tope duro

            if exit_now:
                if hour[i] == _NON_TRADABLE_HOUR:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1

        if not in_position and not pending_exit:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                floor_at_entry = floor_old[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits