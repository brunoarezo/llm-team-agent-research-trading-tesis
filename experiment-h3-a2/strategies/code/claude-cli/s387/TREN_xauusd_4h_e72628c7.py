import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "k_memoria": (3, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, n_salida, k_memoria, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_max = high.rolling(n_canal).max().shift(1)
    canal_min = low.rolling(n_salida).min().shift(1)

    ruptura_bruta = close > canal_max

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["ruptura_bruta"] = ruptura_bruta.astype(float)

    return out


def generate_signals(df, n_canal, n_salida, k_memoria, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    canal_max = high.rolling(n_canal).max().shift(1)
    canal_min = low.rolling(n_salida).min().shift(1)

    ruptura_bruta = (close > canal_max).fillna(False).to_numpy()
    canal_min_arr = canal_min.to_numpy()
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    resultados_historicos = []  # True = ganadora, False = perdedora, orden cronologico
    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            salida_canal = (not np.isnan(canal_min_arr[i])) and (close_arr[i] < canal_min_arr[i])
            salida_tiempo = bars_held >= hold_max
            if salida_canal or salida_tiempo:
                exits[i] = True
                in_position = False
                exit_price = close_arr[i]
                ganadora = exit_price >= entry_price
                resultados_historicos.append(ganadora)
                entry_idx = -1
                entry_price = np.nan
                continue

        if not in_position:
            if i == 0:
                continue
            if not ruptura_bruta[i]:
                continue

            ultimas = resultados_historicos[-k_memoria:]
            interruptor_activo = True
            if len(ultimas) == k_memoria:
                if not any(ultimas):
                    interruptor_activo = False

            if interruptor_activo and (i + 1) < n:
                entries[i + 1] = True
                in_position = True
                entry_idx = i + 1
                entry_price = open_arr[i + 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s