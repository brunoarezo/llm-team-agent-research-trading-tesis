import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (20, 300, "int"),
    "hora_cierre": (14, 20, "int"),
    "hora_salida": (18, 23, "int"),
    "hold_max": (24, 72, "int"),
}


def indicators(df, ma_largo, hora_cierre, hora_salida, hold_max):
    ma = df["close"].rolling(window=ma_largo, min_periods=ma_largo).mean()
    above_ma = (df["close"] > ma).fillna(False).astype(float)

    hours = df.index.hour
    is_close_hour = pd.Series(hours == hora_cierre, index=df.index)
    is_exit_hour = pd.Series(hours == hora_salida, index=df.index)
    bar_bearish = (df["close"] < df["open"]).astype(float)

    weak_close_signal = (is_close_hour & (df["close"] < df["open"])).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma
    out["above_ma"] = above_ma
    out["bar_bearish"] = bar_bearish
    out["is_close_hour"] = is_close_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    out["weak_close_signal"] = weak_close_signal
    return out


def generate_signals(df, ma_largo, hora_cierre, hora_salida, hold_max):
    ind = indicators(df, ma_largo, hora_cierre, hora_salida, hold_max)

    n = len(df)
    hours = df.index.hour.to_numpy()
    dates = df.index.normalize().to_numpy()

    # Señal evaluada al cierre de la barra de hora_cierre: bajista + precio
    # por encima de la media móvil larga (filtro de mercado no bajista).
    signal = (
        (hours == hora_cierre)
        & (df["close"].to_numpy() < df["open"].to_numpy())
        & (ind["above_ma"].to_numpy() > 0.5)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(1, n):
        if not in_position:
            if signal[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            reached_exit_hour = (hours[i] == hora_salida) and (dates[i] > dates[entry_idx])
            forced_out = bars_held >= hold_max
            if reached_exit_hour or forced_out:
                exits[i] = True
                in_position = False

    if in_position and n > 0:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits