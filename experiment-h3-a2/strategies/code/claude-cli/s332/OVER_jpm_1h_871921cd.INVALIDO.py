import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hold_bars": (1, 6, "int"),
    "weak_thr": (-0.05, 0.05, "float"),
    "stop_pct": (0.01, 0.10, "float"),
    "bars_per_day": (5, 9, "int"),
}


def _day_id(df):
    return df.index.normalize()


def indicators(df, hold_bars, weak_thr, stop_pct, bars_per_day):
    day = _day_id(df)
    day_arr = day.values

    n = len(df)
    is_last_bar = np.zeros(n, dtype=bool)
    is_first_bar = np.zeros(n, dtype=bool)

    for i in range(n):
        is_last = (i == n - 1) or (day_arr[i + 1] != day_arr[i])
        is_last_bar[i] = is_last
        is_first = (i == 0) or (day_arr[i - 1] != day_arr[i])
        is_first_bar[i] = is_first

    # open del primer bar del día, propagado hacia adelante (solo con info ya conocida)
    open_first_of_day = pd.Series(np.where(is_first_bar, df["open"].values, np.nan), index=df.index)
    open_first_of_day = open_first_of_day.ffill()

    close = df["close"]
    ret_dia_ultima_barra = pd.Series(
        np.where(is_last_bar, close.values / open_first_of_day.values - 1.0, np.nan),
        index=df.index,
    )
    # ret_dia queda definido solo en la barra de cierre del día; se propaga hasta
    # la próxima barra de cierre para poder consultarlo, pero solo usando el
    # valor ya calculado en el pasado (ffill, nunca bfill).
    ret_dia_ultima_barra_ffill = ret_dia_ultima_barra.ffill()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["open_first_of_day"] = open_first_of_day
    out["ret_dia_ultima_barra"] = ret_dia_ultima_barra
    out["ret_dia_ultima_barra_ffill"] = ret_dia_ultima_barra_ffill
    out["weak_thr"] = weak_thr
    out["stop_pct"] = stop_pct
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hold_bars, weak_thr, stop_pct, bars_per_day):
    ind = indicators(df, hold_bars, weak_thr, stop_pct, bars_per_day)
    n = len(df)

    is_last_bar = ind["is_last_bar"].values
    is_first_bar = ind["is_first_bar"].values
    ret_dia = ind["ret_dia_ultima_barra"].values
    open_ = df["open"].values
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Entrada: cierre de la última barra del día si el retorno intradía de esa
    # sesión (ya cerrada en ese instante) cumple el filtro de debilidad.
    for i in range(n):
        if is_last_bar[i] and not np.isnan(ret_dia[i]) and ret_dia[i] <= weak_thr:
            entries[i] = True

    # Salida: hold_bars barras después de una entrada, contando barras desde
    # el inicio de la sesión siguiente. Además, salida de seguridad si la
    # apertura de la sesión siguiente cae por debajo de stop_pct respecto al
    # precio de entrada (se evalúa en la primera barra de esa sesión).
    entry_price = np.nan
    bars_since_entry = None
    stop_active = False

    for i in range(n):
        if bars_since_entry is not None:
            bars_since_entry += 1

            # Chequeo de stop en la primera barra de la sesión posterior a la entrada
            if is_first_bar[i] and stop_active:
                if open_[i] <= entry_price * (1.0 - stop_pct):
                    exits[i] = True
                    bars_since_entry = None
                    stop_active = False
                else:
                    stop_active = False

            if bars_since_entry is not None and bars_since_entry >= hold_bars:
                exits[i] = True
                bars_since_entry = None

        if entries[i]:
            entry_price = close[i]
            bars_since_entry = 0
            stop_active = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits