import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (8, 30, "int"),
    "concentracion_max": (0.2, 0.7, "float"),
    "avance_min": (0.5, 3.0, "float"),
    "tenencia": (6, 20, "int"),
}


def indicators(df, ventana, concentracion_max, avance_min, tenencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    avance = close - close.shift(ventana)
    diff_abs = close.diff().abs()
    max_diff = diff_abs.rolling(ventana).max()

    avance_abs = avance.abs()
    concentracion = (max_diff / avance_abs.replace(0.0, np.nan)).reindex(df.index)

    floor3 = low.rolling(3).min().shift(1)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "avance": avance,
            "max_diff": max_diff,
            "concentracion": concentracion,
            "floor3": floor3,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana, concentracion_max, avance_min, tenencia):
    ind = indicators(df, ventana, concentracion_max, avance_min, tenencia)

    n = len(df)
    hour = df.index.hour
    not_midnight = (hour != 0)

    cond_avance = ind["avance"] >= (avance_min * ind["atr20"])
    cond_concentracion = ind["concentracion"] <= concentracion_max
    signal_ok = (cond_avance & cond_concentracion & pd.Series(not_midnight, index=df.index))
    signal_ok = signal_ok.fillna(False).to_numpy(dtype=bool)

    close_arr = df["close"].to_numpy(dtype=float)
    floor_arr = ind["floor3"].to_numpy(dtype=float)
    hour_arr = hour.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            if pending_exit:
                if hour_arr[i] != 0:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_idx = -1
            else:
                bars_held = i - entry_idx
                exit_now = False

                f = floor_arr[i]
                if not np.isnan(f) and close_arr[i] < f:
                    exit_now = True
                if bars_held >= tenencia:
                    exit_now = True

                if exit_now:
                    if hour_arr[i] == 0:
                        pending_exit = True
                    else:
                        exits[i] = True
                        in_position = False
                        entry_idx = -1

        if (not in_position) and (not pending_exit) and signal_ok[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits