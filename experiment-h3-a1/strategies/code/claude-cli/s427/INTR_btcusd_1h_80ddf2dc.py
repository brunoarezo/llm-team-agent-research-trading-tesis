import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "asia_window_bars": (4, 20, "int"),
    "asia_drop_pct": (0.0, 2.0, "float"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, entry_hour, asia_window_bars, asia_drop_pct, hold_bars):
    close = df["close"]
    low = df["low"]

    hours = df.index.hour

    # Rendimiento acumulado de la ventana asiática (close actual vs close
    # de asia_window_bars barras atrás), calculado en cada barra usando
    # solo información pasada.
    asia_ret_pct = (close / close.shift(asia_window_bars) - 1.0) * 100.0

    # Mínimo de la ventana asiática terminando en la barra actual (incluye
    # la barra actual), solo con datos pasados/presentes.
    asia_window_min = low.rolling(window=asia_window_bars, min_periods=asia_window_bars).min()

    is_entry_hour = pd.Series(hours == entry_hour, index=df.index)

    out = pd.DataFrame(
        {
            "asia_ret_pct": asia_ret_pct,
            "asia_window_min": asia_window_min,
            "is_entry_hour": is_entry_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, asia_window_bars, asia_drop_pct, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_hour, asia_window_bars, asia_drop_pct, hold_bars)
    asia_ret_pct = ind["asia_ret_pct"]
    asia_window_min = ind["asia_window_min"]
    hours = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Se evalúa la condición en la barra inmediatamente ANTERIOR a
    # entry_hour, y si se cumple, la entrada se marca en esa misma barra
    # (su cierre), que es el cierre "inmediatamente anterior a entry_hour".
    prev_hour = (entry_hour - 1) % 24
    is_prev_hour = hours == prev_hour

    in_position = False
    exit_idx = -1
    stop_level = np.nan

    close_vals = close.values
    low_vals = df["low"].values
    asia_ret_vals = asia_ret_pct.values
    asia_min_vals = asia_window_min.values

    for i in range(n):
        # Gestión de salida de posición abierta (se evalúa antes de
        # considerar nuevas entradas en la misma barra)
        if in_position:
            hit_stop = close_vals[i] < stop_level if not np.isnan(stop_level) else False
            if i >= exit_idx or hit_stop:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
                exit_idx = -1

        if in_position:
            # ya en posición, no se evalúan nuevas entradas
            continue

        if is_prev_hour[i] and not np.isnan(asia_ret_vals[i]):
            if asia_ret_vals[i] <= -abs(asia_drop_pct):
                entries.iloc[i] = True
                in_position = True
                stop_level = asia_min_vals[i]
                exit_idx = i + hold_bars

    return entries, exits