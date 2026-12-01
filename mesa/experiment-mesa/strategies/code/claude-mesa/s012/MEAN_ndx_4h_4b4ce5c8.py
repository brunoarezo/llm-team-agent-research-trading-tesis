import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_peak": (10, 200, "int"),
    "k_dd": (1.0, 4.0, "float"),
}

_W_STD = 500          # ventana fija de la escala interna (sigma de la propia serie dd)
_ALLOWED_HOURS = (4, 8, 12, 16, 20)
_MAX_HOLD = 30         # tope constante de tenencia (barras)
_EXIT_FRAC = 0.5       # fracción del dd de entrada que dispara la salida


def indicators(df, w_peak, k_dd):
    w_peak = int(w_peak)

    close = df["close"]

    # Techo rodante: máximo de los cierres de las últimas w_peak barras, incluida la actual.
    peak = close.rolling(window=w_peak, min_periods=w_peak).max()

    # Descuelgue respecto a ese techo.
    dd = (peak - close) / peak

    # Escala interna: desviación típica de la propia serie dd sobre las 500 barras
    # ANTERIORES (shift(1) para no usar la barra actual en su propia escala).
    s = dd.shift(1).rolling(window=_W_STD, min_periods=_W_STD).std()

    threshold = k_dd * s

    out = pd.DataFrame(
        {
            "peak": peak,
            "dd": dd,
            "s": s,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_peak, k_dd):
    ind = indicators(df, w_peak, k_dd)

    dd_vals = ind["dd"].to_numpy()
    thresh_vals = ind["threshold"].to_numpy()
    hour_vals = np.asarray(df.index.hour)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_dd = None
    bars_held = 0
    pending_exit = False  # salida disparada en barra de 00:00, se ejecuta en la siguiente

    for t in range(n):
        if in_position:
            bars_held += 1

            if pending_exit:
                # Ejecuta al cierre de la primera barra operable siguiente (04:00).
                exits[t] = True
                in_position = False
                entry_dd = None
                bars_held = 0
                pending_exit = False
                continue

            cur_dd = dd_vals[t]
            trigger = False

            if not np.isnan(cur_dd) and cur_dd <= _EXIT_FRAC * entry_dd:
                trigger = True
            if bars_held >= _MAX_HOLD:
                trigger = True

            if trigger:
                if hour_vals[t] == 0:
                    # Barra de 00:00: se posterga la salida a la siguiente barra operable.
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_dd = None
                    bars_held = 0
        else:
            if hour_vals[t] in _ALLOWED_HOURS:
                cur_dd = dd_vals[t]
                cur_thresh = thresh_vals[t]
                if (
                    not np.isnan(cur_dd)
                    and not np.isnan(cur_thresh)
                    and cur_dd > cur_thresh
                ):
                    entries[t] = True
                    in_position = True
                    entry_dd = cur_dd
                    bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s