import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),        # nº de barra de 15min de la sesion (1=primera) en la que se evalua la entrada
    "disloc": (0.2, 2.0, "float"),    # dislocacion minima vs open_sesion, en multiplos de ATR diario
    "atr_n": (5, 30, "int"),          # nº de dias previos completos usados para el ATR diario
    "hold_bars": (2, 20, "int"),      # nº maximo de barras de 15min en posicion
    "hora_limite": (10.5, 13.5, "float"),  # hora (decimal) de fin de la ventana de mañana europea
}


def _session_frame(df, n_barras, disloc, atr_n, hold_bars, hora_limite):
    """Construye las columnas continuas comunes a indicators() y generate_signals()."""
    idx = df.index
    day_key = idx.normalize()

    # --- posicion de la barra dentro de la sesion (1 = primera barra del dia) ---
    bar_of_day = pd.Series(1, index=idx).groupby(day_key).cumcount() + 1

    # --- apertura de la sesion: open de la primera barra de cada dia ---
    open_sesion = df["open"].groupby(day_key).transform("first")

    # --- ATR diario, calculado SOLO con dias completos anteriores (sin lookahead) ---
    daily = df.groupby(day_key).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)  # shift(1): solo dias ya cerrados

    atr_mapped = day_key.map(atr_daily)
    atr_mapped = pd.Series(atr_mapped, index=idx)

    # --- hora del dia en formato decimal (p.ej. 10:15 -> 10.25) ---
    time_of_day = idx.hour + idx.minute / 60.0

    displacement = open_sesion - df["close"]          # positivo si el precio cayo por debajo de la apertura
    threshold = disloc * atr_mapped

    out = pd.DataFrame(
        {
            "open_sesion": open_sesion,
            "bar_of_day": bar_of_day.astype(float),
            "atr_daily": atr_mapped,
            "displacement": displacement,
            "threshold": threshold,
            "time_of_day": time_of_day,
        },
        index=idx,
    )
    return out


def indicators(df, n_barras, disloc, atr_n, hold_bars, hora_limite):
    ind = _session_frame(df, n_barras, disloc, atr_n, hold_bars, hora_limite)
    return ind


def generate_signals(df, n_barras, disloc, atr_n, hold_bars, hora_limite):
    ind = _session_frame(df, n_barras, disloc, atr_n, hold_bars, hora_limite)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    open_sesion = ind["open_sesion"].to_numpy()
    bar_of_day = ind["bar_of_day"].to_numpy()
    displacement = ind["displacement"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    time_of_day = ind["time_of_day"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            cond_recover = close[i] >= open_sesion[i]
            cond_hold = bars_held >= hold_bars
            cond_time = time_of_day[i] >= hora_limite
            if cond_recover or cond_hold or cond_time:
                exits_arr[i] = True
                in_pos = False
                bars_held = 0
                continue  # no reevaluar entrada en la misma barra en que se cierra

        if not in_pos:
            th = threshold[i]
            if (
                bar_of_day[i] == n_barras
                and not np.isnan(th)
                and displacement[i] > th
            ):
                entries_arr[i] = True
                in_pos = True
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits