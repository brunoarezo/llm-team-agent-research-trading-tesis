import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (12, 24, "int"),
    "d_frac": (0.3, 0.7, "float"),
    "hold_mult": (0.5, 1.1, "float"),
}

ALLOWED_HOURS = {10, 12, 14, 16, 18, 20, 22}
BREAK_BPS = 3.0  # 3 puntos basicos, constante escrita


def _bps_to_frac(bps):
    return bps / 10000.0


def _get_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, w, d_frac, hold_mult):
    close = df["close"]
    high = df["high"]

    hour = _get_hour(df)
    allowed = hour.isin(ALLOWED_HOURS)

    # Maximo de los high de las w barras anteriores, SIN incluir la barra en curso
    prior_high_max = high.shift(1).rolling(window=w, min_periods=w).max()

    # Posicion (indice de barra, offset 1..w hacia atras) donde se alcanzo ese maximo,
    # calculado solo con barras ya cerradas.
    prior_high_shift1 = high.shift(1)

    def argmax_age(arr):
        # arr tiene longitud w, orden cronologico ascendente (mas viejo primero, mas nuevo al final)
        # posicion del maximo (ultima ocurrencia si hay ties, criterio estandar de argmax numpy toma la primera)
        idx = np.argmax(arr)
        # edad = numero de barras desde esa barra hasta la barra en curso (la ultima del arr es shift(1), es decir 1 barra atras)
        # arr[-1] corresponde a shift(1) -> edad 1 ; arr[0] corresponde a shift(w) -> edad w
        age = w - idx
        return age

    age_of_max = prior_high_shift1.rolling(window=w, min_periods=w).apply(argmax_age, raw=True)

    d = max(2.0, round(d_frac * w))

    level_break_frac = _bps_to_frac(BREAK_BPS)
    breakout_margin = (close - prior_high_max) / prior_high_max

    old_enough = age_of_max >= d

    cond_break = breakout_margin > level_break_frac
    cond_old = old_enough

    broken_level = prior_high_max  # nivel roto, para la salida (b)

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["age_of_max"] = age_of_max
    out["d_threshold"] = d
    out["breakout_margin"] = breakout_margin
    out["allowed_hour"] = allowed.astype(float)
    out["cond_break"] = cond_break.astype(float)
    out["cond_old"] = cond_old.astype(float)
    out["broken_level"] = broken_level
    out["hour"] = hour.astype(float)

    return out


def generate_signals(df, w, d_frac, hold_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, w, d_frac, hold_mult)
    allowed_hour = ind["allowed_hour"] > 0.5
    cond_break = ind["cond_break"] > 0.5
    cond_old = ind["cond_old"] > 0.5
    broken_level = ind["broken_level"]

    hold = min(round(hold_mult * w), 36)

    raw_entry = allowed_hour & cond_break & cond_old & broken_level.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    level_break_frac = _bps_to_frac(BREAK_BPS)

    allowed_arr = allowed_hour.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    broken_level_arr = broken_level.to_numpy()

    in_position = False
    entry_bar = -1
    entry_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_exit = False  # salida pendiente de postergar a proxima barra permitida

    for i in range(n):
        is_allowed = allowed_arr[i]

        if in_position:
            # condicion de postergacion: toda salida se ejecuta solo en barra permitida
            if is_allowed:
                time_exit = (i - entry_bar) >= hold
                fail_exit = False
                if not np.isnan(entry_level):
                    fail_exit = close_arr[i] < entry_level * (1.0 - level_break_frac)

                if pending_exit or time_exit or fail_exit:
                    exits_arr[i] = True
                    in_position = False
                    entry_bar = -1
                    entry_level = np.nan
                    pending_exit = False
            else:
                # chequear si la condicion de salida se cumple en barra no permitida -> marcar pendiente
                if not np.isnan(entry_level):
                    fail_exit_np = close_arr[i] < entry_level * (1.0 - level_break_frac)
                else:
                    fail_exit_np = False
                time_exit_np = (i - entry_bar) >= hold
                if fail_exit_np or time_exit_np:
                    pending_exit = True
        else:
            if is_allowed and raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar = i
                entry_level = broken_level_arr[i]
                pending_exit = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits