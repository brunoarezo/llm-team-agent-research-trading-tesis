import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_tokio": (11, 17, "int"),
    "umbral_subida_extrema": (0.005, 0.05, "float"),
    "hold_max_barras": (5, 30, "int"),
}


def indicators(df, hora_cierre_tokio, umbral_subida_extrema, hold_max_barras):
    idx = df.index
    dates = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx).normalize()

    session_open = df.groupby(dates)["open"].transform("first")
    session_return = (df["close"] / session_open) - 1.0

    hours = idx.hour if hasattr(idx, "hour") else pd.to_datetime(idx).hour
    is_close_bar = (hours == hora_cierre_tokio).astype(float)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, hora_cierre_tokio, umbral_subida_extrema, hold_max_barras):
    ind = indicators(df, hora_cierre_tokio, umbral_subida_extrema, hold_max_barras)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    dates = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx).normalize()
    dates_arr = np.asarray(dates)

    is_close_bar = ind["is_close_bar"].values.astype(bool)
    session_return = ind["session_return"].values

    entry_condition = is_close_bar & (session_return <= umbral_subida_extrema)

    in_position = False
    for i in range(n):
        if not in_position and entry_condition[i]:
            entries.iloc[i] = True
            in_position = True
            entry_date = dates_arr[i]

            max_j = min(i + hold_max_barras, n - 1)
            exit_pos = None
            for j in range(i + 1, max_j + 1):
                if dates_arr[j] > entry_date:
                    exit_pos = j
                    break
            if exit_pos is None:
                exit_pos = max_j

            exits.iloc[exit_pos] = True
            in_position = False

    return entries, exits