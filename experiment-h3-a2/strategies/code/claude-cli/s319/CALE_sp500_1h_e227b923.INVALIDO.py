import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_periodo": (10, 60, "int"),
    "barras_antes_cierre": (1, 5, "int"),
    "hold_max": (4, 15, "int"),
}


def indicators(df, ma_periodo, barras_antes_cierre, hold_max):
    close = df["close"]
    ma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()

    dow = df.index.dayofweek  # 0=lunes, 4=viernes
    dow_ser = pd.Series(dow, index=df.index)

    is_friday = dow_ser == 4
    is_monday = dow_ser == 0

    # Contador de barras restantes hasta el final de la sesión (dentro del día)
    day_key = df.index.normalize()
    day_key_ser = pd.Series(day_key, index=df.index)
    pos_in_day = day_key_ser.groupby(day_key_ser).cumcount()
    day_size = day_key_ser.groupby(day_key_ser).transform("size")
    bars_left_in_day = (day_size - 1 - pos_in_day).astype(float)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ma"] = ma
    out["dow"] = dow_ser.astype(float)
    out["bars_left_in_day"] = bars_left_in_day
    out["above_ma"] = (close > ma).astype(float)
    out["is_friday"] = is_friday.astype(float)
    out["is_monday"] = is_monday.astype(float)
    return out


def generate_signals(df, ma_periodo, barras_antes_cierre, hold_max):
    close = df["close"]
    ind = indicators(df, ma_periodo, barras_antes_cierre, hold_max)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_friday = ind["is_friday"].astype(bool)
    is_monday = ind["is_monday"].astype(bool)
    above_ma = ind["above_ma"].astype(bool)
    bars_left = ind["bars_left_in_day"]

    # Entrada: en el viernes, cuando quedan exactamente `barras_antes_cierre`
    # barras hasta el cierre de la sesión, y el cierre está por encima de la MA.
    entry_cond = is_friday & (bars_left == float(barras_antes_cierre)) & above_ma
    entries[entry_cond] = True

    # Salida: primera barra de la sesión del lunes (o primer día hábil
    # siguiente si el lunes es festivo/no está en los datos) -> primera barra
    # cuyo día calendario difiere del día de la entrada y que sea la primera
    # barra de esa sesión (pos_in_day == 0), buscada tras cada entrada.
    day_key = df.index.normalize()
    day_key_ser = pd.Series(day_key, index=df.index)
    pos_in_day = day_key_ser.groupby(day_key_ser).cumcount()
    is_first_of_day = (pos_in_day == 0)

    n = len(df)
    in_position = False
    bars_held = 0
    entry_day = None

    entries_arr = entries.values
    is_first_of_day_arr = is_first_of_day.values
    day_key_arr = day_key.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida natural: primera barra de un día distinto al de entrada
            if is_first_of_day_arr[i] and day_key_arr[i] != entry_day:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_day = None
                continue
            # Salida forzada por límite de barras en posición
            if bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_day = None
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_day = day_key_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits