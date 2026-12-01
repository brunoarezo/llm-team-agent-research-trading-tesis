import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "n_atr": (8, 30, "int"),
    "k_rango": (0.5, 1.8, "float"),
    "hold_bars": (2, 10, "int"),
    "k_stop": (0.8, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, n_atr, k_rango, hold_bars, k_stop):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    bar_range = df["high"] - df["low"]
    rango_umbral = k_rango * atr

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    stop_level = df["low"] - k_stop * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["rango_umbral"] = rango_umbral
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_entrada, n_atr, k_rango, hold_bars, k_stop):
    ind = indicators(df, hora_entrada, n_atr, k_rango, hold_bars, k_stop)

    atr_valido = ind["atr"].notna()
    condicion_quietud = ind["bar_range"] < ind["rango_umbral"]
    es_hora = ind["es_hora_entrada"] > 0.5

    entries = (es_hora & condicion_quietud & atr_valido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = df["close"].to_numpy()
    stop_arr = ind["stop_level"].to_numpy()

    for i in entry_idx:
        # salida por tiempo
        j_time = i + hold_bars
        # salida anticipada: primer cierre por debajo del stop, buscando
        # desde la barra siguiente a la entrada hasta el límite temporal
        j_stop = None
        stop_ref = stop_arr[i]
        if not np.isnan(stop_ref):
            limite = min(j_time, n - 1)
            for j in range(i + 1, limite + 1):
                if close_arr[j] < stop_ref:
                    j_stop = j
                    break

        if j_stop is not None:
            exits.iloc[j_stop] = True
        elif j_time < n:
            exits.iloc[j_time] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits