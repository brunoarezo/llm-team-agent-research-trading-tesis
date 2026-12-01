import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "skip_open_bars": (1, 5, "int"),
    "hold_max": (5, 60, "int"),
}

# Horario de sesión regular (hora local del mercado, barras horarias)
_SESSION_OPEN_HOUR = 9
_SESSION_CLOSE_HOUR = 16


def _session_timing(index, skip_open_bars):
    """Calcula, a partir únicamente del timestamp de cada barra (nunca de
    barras futuras ni de datos de precio), cuántas barras han pasado desde
    la apertura de la sesión y si la barra actual está dentro de la
    ventana de 'skip_open_bars' barras antes del cierre de la sesión.

    bars_since_open: orden secuencial de la barra dentro de su día de
    calendario (cumcount solo mira hacia atrás, no hay fuga de futuro).

    near_close: se deriva exclusivamente de la hora de la propia barra y
    del horario fijo de cierre de la sesión regular, por lo que no
    requiere conocer cuántas barras más existirán ese día (eso sí sería
    información futura).
    """
    dates = pd.Series(index.date, index=index)
    bars_since_open = dates.groupby(dates).cumcount()

    hours = pd.Series(index.hour, index=index)
    # Barras que faltan hasta el cierre, asumiendo barras horarias y
    # cierre fijo a _SESSION_CLOSE_HOUR. Es una función determinista del
    # propio timestamp, no de barras futuras del dataframe.
    bars_to_close = (_SESSION_CLOSE_HOUR - hours).clip(lower=0)
    near_close = bars_to_close < skip_open_bars

    return bars_since_open, near_close


def indicators(df_a, df_b, z_window, z_entry, z_exit, skip_open_bars, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    # Media y desviación móviles calculadas íntegramente sobre barras
    # ANTERIORES a la actual: se desplaza la serie una barra antes de
    # aplicar el rolling, de modo que la ventana [t-window, t-1] nunca
    # incluye la barra t.
    spread_prev = spread.shift(1)
    mean = spread_prev.rolling(window=z_window, min_periods=z_window).mean()
    std = spread_prev.rolling(window=z_window, min_periods=z_window).std()

    zscore = (spread - mean) / std

    bars_since_open, near_close = _session_timing(df_a.index, skip_open_bars)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "bars_since_open": bars_since_open,
            "near_close": near_close,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, skip_open_bars, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, skip_open_bars, hold_max)

    zscore = ind["zscore"]
    bars_since_open = ind["bars_since_open"]
    near_close = ind["near_close"]

    n = len(df_a)
    idx = df_a.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    # Estado de la posición simulada: 0 = plana, 1 = larga de spread,
    # -1 = corta de spread. Se recorre en orden temporal usando solo
    # información disponible hasta la barra actual (ninguna barra futura).
    position = 0
    bars_in_position = 0

    z_vals = zscore.to_numpy()
    open_ok = (bars_since_open.to_numpy() >= skip_open_bars)
    near_close_vals = near_close.to_numpy()

    for i in range(n):
        z = z_vals[i]
        valid = not math.isnan(z)

        if position == 0:
            if valid and open_ok[i] and not near_close_vals[i]:
                if z < -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_in_position = 0
                elif z > z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = False

            if valid and abs(z) < z_exit:
                should_exit = True
            if bars_in_position >= hold_max:
                should_exit = True
            if near_close_vals[i]:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_position = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short