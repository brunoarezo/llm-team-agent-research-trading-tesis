import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 16, "int"),
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (0, 6, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, hora_apertura, hora_cierre, hora_salida, hold_max):
    hour = df.index.hour
    date_key = df.index.normalize()

    is_apertura = pd.Series(hour == hora_apertura, index=df.index)
    is_cierre = pd.Series(hour == hora_cierre, index=df.index)
    is_salida = pd.Series(hour == hora_salida, index=df.index)

    apertura_price_raw = df["close"].where(is_apertura)
    apertura_price_filled = apertura_price_raw.groupby(date_key).ffill()

    session_return = (df["close"] - apertura_price_filled) / apertura_price_filled

    out = pd.DataFrame(
        {
            "apertura_price": apertura_price_filled,
            "session_return": session_return,
            "is_cierre_bar": is_cierre.astype(float),
            "is_salida_bar": is_salida.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, hora_cierre, hora_salida, hold_max):
    ind = indicators(df, hora_apertura, hora_cierre, hora_salida, hold_max)

    session_return = ind["session_return"].to_numpy()
    is_cierre = ind["is_cierre_bar"].to_numpy().astype(bool)
    is_salida = ind["is_salida_bar"].to_numpy().astype(bool)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if is_salida[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            ret = session_return[i]
            if is_cierre[i] and not np.isnan(ret) and ret > 0:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits