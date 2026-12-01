import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "rango_n": (5, 40, "int"),
    "rango_k": (0.4, 1.6, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, rango_n, rango_k, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_n_i = int(rango_n)

    range_val = high.rolling(rango_n_i).max() - low.rolling(rango_n_i).min()
    median_range = range_val.rolling(250, min_periods=50).median()
    range_ratio = range_val / median_range.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(rango_n_i).mean()

    out = pd.DataFrame(index=df.index)
    out["range_val"] = range_val
    out["median_range"] = median_range
    out["range_ratio"] = range_ratio
    out["atr"] = atr
    return out


def generate_signals(df, hora_entrada, rango_n, rango_k, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, rango_n, rango_k, hold_bars, stop_atr)
    range_val = ind["range_val"]
    median_range = ind["median_range"]
    atr = ind["atr"]

    hold_bars_i = int(hold_bars)

    # snap el parametro (0-22) a la hora par mas cercana, que es la que
    # realmente puede aparecer en barras de 2h (00:00, 02:00, ..., 22:00)
    entry_hour = (int(hora_entrada) // 2) * 2

    # rango contenido: rango de las ultimas rango_n barras por debajo de
    # su mediana historica multiplicada por rango_k
    contained = range_val < (median_range * rango_k)
    # se exige que la condicion se haya verificado en la barra previa,
    # ya cerrada, nunca en la barra de entrada misma
    contained_prev = contained.shift(1).fillna(False).astype(bool)

    hour_match = (df.index.hour == entry_hour)

    entries_candidate = (hour_match & contained_prev).fillna(False).to_numpy()

    n = len(df)
    open_vals = df["open"].to_numpy(dtype=float)
    low_vals = df["low"].to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    for i in range(n):
        if in_position:
            continue
        if not entries_candidate[i]:
            continue

        entry_price = open_vals[i]
        a = atr_vals[i]
        if not np.isfinite(a):
            a = 0.0
        stop_price = entry_price - stop_atr * a

        target_exit = min(i + hold_bars_i, n - 1)
        exit_i = target_exit
        for j in range(i + 1, target_exit + 1):
            if low_vals[j] <= stop_price:
                exit_i = j
                break

        entries[i] = True
        exits[exit_i] = True
        in_position = True

        if exit_i == i:
            in_position = False

    # libera la posicion en la barra de salida
    for i in range(n):
        if exits[i]:
            in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s