import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # ventana de la media de referencia para la desviación
    "vol_n": (60, 200, "int"),      # ventana de volatilidad realizada (normalizador), ~120 razonable
    "dev_thr": (1.0, 5.0, "float"), # umbral de desviación normalizada (en "unidades de vol")
    "exit_ma": (5, 20, "int"),      # media corta usada como gatillo de salida
    "hold_max": (5, 40, "int"),     # barras máximas de tenencia
}


def indicators(df, ma_n, vol_n, dev_thr, exit_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()
    ma = close.rolling(ma_n).mean()

    # Desviación acumulada respecto a la media, normalizada por volatilidad realizada.
    dev = (close - ma) / (ma * vol)

    # Posición del cierre dentro del rango de la barra (0 = en el low, 1 = en el high).
    bar_range = (high - low).replace(0, np.nan)
    range_pos = (close - low) / bar_range

    exit_ma_series = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["dev"] = dev
    out["range_pos"] = range_pos
    out["exit_ma"] = exit_ma_series
    return out


def generate_signals(df, ma_n, vol_n, dev_thr, exit_ma, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, vol_n, dev_thr, exit_ma, hold_max)

    # Todas las series usadas para decidir la entrada en la barra actual se
    # desplazan una barra: solo se conoce información hasta el cierre anterior.
    dev_shift = ind["dev"].shift(1)
    range_pos_shift = ind["range_pos"].shift(1)

    entry_raw = (dev_shift < -dev_thr) & (range_pos_shift > 0.25)
    entry_raw = entry_raw.fillna(False)

    exit_ma_series = ind["exit_ma"]
    cross_up = (close > exit_ma_series) & (close.shift(1) <= exit_ma_series.shift(1))
    cross_up = cross_up.fillna(False)

    n = len(df)
    entry_vals = entry_raw.to_numpy()
    cross_vals = cross_up.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if cross_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits