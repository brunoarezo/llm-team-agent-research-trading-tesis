import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "n_ref": (1, 8, "int"),
    "factor": (0.8, 2.0, "float"),
    "ventana_mediana": (5, 40, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_entrada, n_ref, factor, ventana_mediana, hold_bars):
    n_ref_i = max(1, int(round(n_ref)))
    window_bars = max(5, int(round(ventana_mediana)) * 24)
    min_p = max(5, window_bars // 4)

    volume = df["volume"].astype(float)

    # Suma de tick-volume de las n_ref barras previas ya CERRADAS
    # (shift(1) excluye la barra en curso, que aún no cerró).
    tick_vol_ref = volume.rolling(n_ref_i).sum().shift(1)

    # Mediana móvil de esa métrica (referencia de actividad "normal").
    median_ref = tick_vol_ref.rolling(window_bars, min_periods=min_p).median()
    median_ref = median_ref.replace(0.0, np.nan)

    ratio = tick_vol_ref / median_ref

    out = pd.DataFrame(index=df.index)
    out["tick_vol_ref"] = tick_vol_ref
    out["median_ref"] = median_ref
    out["ratio"] = ratio
    out["hour"] = df.index.hour
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, hora_entrada, n_ref, factor, ventana_mediana, hold_bars):
    ind = indicators(df, hora_entrada, n_ref, factor, ventana_mediana, hold_bars)

    hora_i = int(round(hora_entrada))
    hold_i = max(1, int(round(hold_bars)))

    cond_time = (ind["hour"] == hora_i) & (ind["dow"] <= 4)  # lunes-viernes, fixing europeo
    cond_vol = ind["ratio"] > factor

    entries_raw = (cond_time & cond_vol).fillna(False).to_numpy()

    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if close_arr[i] < entry_low or bars_since_entry >= hold_i:
                exits_arr[i] = True
                in_position = False
                entry_low = np.nan
                bars_since_entry = 0

        if (not in_position) and entries_raw[i]:
            entries_arr[i] = True
            in_position = True
            entry_low = low_arr[i]
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits