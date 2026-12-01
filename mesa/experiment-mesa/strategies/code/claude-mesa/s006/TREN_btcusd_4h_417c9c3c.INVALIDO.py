import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_low": (25, 90, "int"),
    "w_rec": (3, 8, "int"),
    "hold": (14, 30, "int"),
    "w_trail": (4, 10, "int"),
}


def indicators(df, w_low, w_rec, hold, w_trail):
    low = df["low"]
    close = df["close"]

    # minimo de las w_rec barras recientes (excluyendo la actual, se desplaza 1)
    recent_low_min = low.rolling(window=w_rec, min_periods=w_rec).min().shift(1)

    # minimo de la ventana larga previa a las w_rec recientes
    long_low_min = low.rolling(window=w_low, min_periods=w_low).min().shift(1 + w_rec)

    # maximo de los cierres del tramo de la barrida (ultimas w_rec barras, excluyendo actual)
    recent_close_max = close.rolling(window=w_rec, min_periods=w_rec).max().shift(1)

    # maximo de los cierres de la ventana larga previa (contexto de medio plazo alcista)
    long_close_max = close.rolling(window=w_low, min_periods=w_low).max().shift(1 + w_rec)

    # minimo de cierres de las w_trail barras inmediatamente anteriores (para el trailing stop)
    trail_close_min = close.rolling(window=w_trail, min_periods=w_trail).min().shift(1)

    out = pd.DataFrame(
        {
            "recent_low_min": recent_low_min,
            "long_low_min": long_low_min,
            "recent_close_max": recent_close_max,
            "long_close_max": long_close_max,
            "close": close,
            "trail_close_min": trail_close_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_low, w_rec, hold, w_trail):
    ind = indicators(df, w_low, w_rec, hold, w_trail)

    n = len(df)
    close = df["close"]

    cond_sweep = ind["recent_low_min"] < ind["long_low_min"]
    cond_recover = close > ind["recent_close_max"]
    cond_context = close > ind["long_close_max"]

    raw_signal = (cond_sweep & cond_recover & cond_context).fillna(False)

    # excluir barras de medianoche (hora del broker 00:00)
    hours = pd.Series(df.index, index=df.index).apply(
        lambda x: x.hour if hasattr(x, "hour") else 0
    )
    is_midnight = (hours == 0)

    raw_signal = raw_signal & (~is_midnight)

    close_vals = close.to_numpy()
    trail_vals = ind["trail_close_min"].to_numpy()
    raw_signal_vals = raw_signal.to_numpy()
    midnight_vals = is_midnight.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit = False

    for t in range(n):
        if pending_exit:
            # ejecutar el cierre en esta barra (ya se desplazo si la barra
            # de disparo era medianoche)
            exits[t] = True
            in_position = False
            pending_exit = False
            entry_idx = -1
            continue

        if in_position:
            bars_since_entry = t - entry_idx
            cond_hold = bars_since_entry >= hold
            cond_trail = False
            if not np.isnan(trail_vals[t]):
                cond_trail = close_vals[t] < trail_vals[t]

            if cond_hold or cond_trail:
                if midnight_vals[t]:
                    # diferir el cierre a la barra siguiente (04:00)
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
            continue

        if not in_position and raw_signal_vals[t]:
            entries[t] = True
            in_position = True
            entry_idx = t

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s