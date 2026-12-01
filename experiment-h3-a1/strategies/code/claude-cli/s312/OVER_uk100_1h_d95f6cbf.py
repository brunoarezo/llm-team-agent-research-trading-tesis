import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 17, "int"),
    "mult_rango": (0.6, 1.6, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (0, 3, "int"),
    "max_bars": (4, 20, "int"),
}


def indicators(df, hora_cierre, mult_rango, atr_n, hold_bars, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    es_hora_cierre = pd.Series(hora == hora_cierre, index=df.index)

    rango_comprimido = tr < (mult_rango * atr)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["es_hora_cierre"] = es_hora_cierre.astype(float)
    out["rango_comprimido"] = rango_comprimido.astype(float)

    return out


def generate_signals(df, hora_cierre, mult_rango, atr_n, hold_bars, max_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    dia = df.index.date

    es_hora_cierre = hora == hora_cierre
    rango_comprimido = (tr < (mult_rango * atr)).fillna(False)

    entries_raw = es_hora_cierre & rango_comprimido.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dia_arr = np.array(dia)
    hora_arr = np.array(hora)

    in_position = False
    bars_since_entry = 0
    bars_since_new_day = 0
    entry_day = None

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # detectar si esta barra pertenece a un dia distinto al de entrada
            nuevo_dia = dia_arr[i] != entry_day
            if nuevo_dia:
                bars_since_new_day += 1
                # la barra hold_bars posterior a la apertura de la sesion siguiente:
                # bars_since_new_day == 1 es la primera barra del nuevo dia (apertura)
                if (bars_since_new_day - 1) >= hold_bars:
                    exits[i] = True
                    in_position = False
                    bars_since_entry = 0
                    bars_since_new_day = 0
                    entry_day = None
                    continue
            if in_position and bars_since_entry >= max_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                bars_since_new_day = 0
                entry_day = None
                continue

        if not in_position and entries_raw[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            bars_since_new_day = 0
            entry_day = dia_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s