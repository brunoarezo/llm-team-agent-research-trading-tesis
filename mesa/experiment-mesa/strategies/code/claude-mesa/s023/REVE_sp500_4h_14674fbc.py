import numpy as np
import pandas as pd

PARAM_SPACE = {
    "m": (10, 30, "int"),
    "d": (2, 9, "int"),
    "hold": (3, 11, "int"),
}


def indicators(df, m, d, hold):
    """
    Valores continuos intermedios del mecanismo, todos construidos solo con
    datos anteriores a la barra actual t.

    - low_min_O / high_max_O: minimo/maximo del tramo viejo O = [t-m, t-d-1]
    - mid_O: punto medio de O
    - low_min_S: minimo de los low del tramo de estancamiento S = [t-d, t-1]
    - close_max_S: maximo de los cierres de S
    - count_below_mid: cuantos de los d cierres de S quedan por debajo de mid_O
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    width_O = m - d
    if width_O < 1:
        width_O = 1

    # O = bars t-m .. t-d-1 : se obtiene desplazando d+1 y tomando una
    # ventana de (m-d) barras hacia atras. No usa nada de t en adelante.
    low_min_O = low.shift(d + 1).rolling(width_O).min()
    high_max_O = high.shift(d + 1).rolling(width_O).max()
    mid_O = (high_max_O + low_min_O) / 2.0

    # S = bars t-d .. t-1
    low_min_S = low.shift(1).rolling(d).min()
    close_max_S = close.shift(1).rolling(d).max()

    # Conteo de cuantos de los d cierres de S quedan por debajo de mid_O.
    # Se recorre explicitamente cada uno de los d rezagos (k = 0..d-1), todos
    # estrictamente anteriores a t, sin usar informacion futura.
    count_below_mid = pd.Series(0.0, index=df.index)
    for k in range(d):
        shifted_close = close.shift(1 + k)
        below = (shifted_close < mid_O).astype(float)
        # si el dato desplazado no existe todavia, no cuenta ni descuenta
        below = below.where(shifted_close.notna() & mid_O.notna(), 0.0)
        count_below_mid = count_below_mid + below

    out = pd.DataFrame(
        {
            "low_min_O": low_min_O,
            "high_max_O": high_max_O,
            "mid_O": mid_O,
            "low_min_S": low_min_S,
            "close_max_S": close_max_S,
            "count_below_mid": count_below_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, d, hold):
    ind = indicators(df, m, d, hold)

    cond1 = ind["low_min_S"] > ind["low_min_O"]
    cond2 = ind["count_below_mid"] >= (d - 1)
    cond3 = df["close"] > ind["close_max_S"]

    hours = pd.Series(df.index.hour, index=df.index)
    cond4 = hours.isin([16, 20])

    valid_history = ind["mid_O"].notna() & ind["low_min_S"].notna()

    raw_entry = (cond1 & cond2 & cond3 & cond4 & valid_history).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    hour_arr = hours.to_numpy()
    low_min_O_arr = ind["low_min_O"].to_numpy()
    entry_sig_arr = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    HARD_CAP = 12  # tope duro en barras, estrictamente por encima de hold declarado

    state = "flat"  # "flat" | "long" | "pending_exit"
    bars_held = 0
    low_min_O_entry = np.nan

    for i in range(n):
        if state == "flat":
            if entry_sig_arr[i]:
                entries_arr[i] = True
                state = "long"
                bars_held = 0
                low_min_O_entry = low_min_O_arr[i]
        elif state == "long":
            bars_held += 1
            trigger_exit = False

            # (b) invalidacion: nuevo minimo por debajo del minimo de O
            if close_arr[i] < low_min_O_entry:
                trigger_exit = True
            # (a) salida por tiempo
            elif bars_held >= hold:
                trigger_exit = True
            # (c) tope duro
            elif bars_held >= HARD_CAP:
                trigger_exit = True

            if trigger_exit:
                if hour_arr[i] == 0 and i + 1 < n:
                    # la barra de 00:00 no es operable: se posterga al cierre
                    # de la siguiente barra (04:00)
                    state = "pending_exit"
                else:
                    exits_arr[i] = True
                    state = "flat"
        elif state == "pending_exit":
            exits_arr[i] = True
            state = "flat"

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits