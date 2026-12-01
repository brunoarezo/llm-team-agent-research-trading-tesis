import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (6, 24, "int"),
    "conf": (2, 4, "int"),
    "inval_f": (0.3, 1.8, "float"),
}


def indicators(df, k, conf, inval_f):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno logaritmico de cada barra, calculado solo con datos pasados.
    log_ret = np.log(close / close.shift(1))

    # Suma de los ultimos k retornos logaritmicos, terminando en cada barra.
    # block_sum_k.loc[t] = retorno log. neto del bloque [t-k+1, t].
    block_sum_k = log_ret.rolling(k).sum()

    window = conf * k

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["block_sum_k"] = block_sum_k

    # Bloques disjuntos y consecutivos contados hacia atras desde t:
    # bloque j=1 es el mas cercano a t ([t-k+1, t]); j=2 es el anterior
    # ([t-2k+1, t-k]); etc. Se obtienen desplazando block_sum_k hacia atras.
    for j in range(1, conf + 1):
        out[f"block_{j}_sum"] = block_sum_k.shift((j - 1) * k)

    # Ventana completa de formacion: conf*k barras terminando en t.
    out["roll_max_close"] = close.rolling(window).max()
    out["roll_max_high"] = high.rolling(window).max()
    out["roll_min_low"] = low.rolling(window).min()
    out["range_R"] = out["roll_max_high"] - out["roll_min_low"]

    return out


def generate_signals(df, k, conf, inval_f):
    ind = indicators(df, k, conf, inval_f)

    n = len(df)
    close = df["close"].to_numpy()
    idx = df.index

    if isinstance(idx, pd.DatetimeIndex):
        hours = idx.hour.to_numpy()
    else:
        hours = pd.to_datetime(pd.Series(idx)).dt.hour.to_numpy()

    window = conf * k

    block_cols = [f"block_{j}_sum" for j in range(1, conf + 1)]
    block_vals = ind[block_cols].to_numpy()
    blocks_positive = np.all(block_vals > 0, axis=1)

    close_is_max = close == ind["roll_max_close"].to_numpy()
    R_arr = ind["range_R"].to_numpy()

    enough_history = np.arange(n) >= (window - 1)

    # Barra de decision t: no puede ser la barra de las 00:00.
    decision_signal = blocks_positive & close_is_max & enough_history & (hours != 0)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = 0.0
    hold_end_idx = -1

    t = 0
    while t < n:
        if not in_position:
            if decision_signal[t] and not np.isnan(R_arr[t]):
                # La entrada es en la apertura de la barra siguiente a t;
                # si fuese la de las 00:00, se posterga a la siguiente operable.
                e = t + 1
                while e < n and hours[e] == 0:
                    e += 1
                if e < n:
                    entries[e] = True
                    in_position = True
                    entry_idx = e
                    stop_level = close[t] - inval_f * R_arr[t]
                    hold_end_idx = entry_idx + window
                    t = e
                    continue
            t += 1
        else:
            # Se busca el primer evento de salida: ruptura del stop o
            # vencimiento de la tenencia (= horizonte de formacion conf*k).
            d = None
            c = entry_idx
            while c < n:
                if close[c] < stop_level:
                    d = c
                    break
                if c >= hold_end_idx:
                    d = c
                    break
                c += 1

            if d is None:
                # No hay mas barras para disparar la salida: queda abierta
                # hasta el final de la serie disponible.
                break

            ex = d + 1
            while ex < n and hours[ex] == 0:
                ex += 1

            if ex < n:
                exits[ex] = True
                in_position = False
                t = ex
            else:
                # No queda barra operable para ejecutar la salida: la
                # postergacion nunca anula la salida, pero no hay datos
                # futuros disponibles en esta serie para concretarla.
                break

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s