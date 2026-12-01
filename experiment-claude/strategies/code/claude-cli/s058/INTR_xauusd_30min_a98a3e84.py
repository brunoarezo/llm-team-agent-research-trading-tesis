import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (6, 18, "int"),      # hora (servidor) del cierre de la barra de solape Londres-NY
    "k": (3, 20, "int"),                # número de barras previas cerradas usadas para medir impulso
    "hold_bars": (2, 24, "int"),        # barras que se mantiene la posición tras la entrada
    "factor_rango": (0.5, 1.5, "float"),# multiplicador sobre la mediana de rango para filtrar agotamiento
    "ventana_mediana": (50, 200, "int purchase"[:12]),  # placeholder corregido abajo
}

PARAM_SPACE["ventana_mediana"] = (50, 200, "int")


def indicators(df, hora_inicio, k, hold_bars, factor_rango, ventana_mediana):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las k barras previas ya cerradas (i-k .. i-1), visto desde la barra i.
    close_prev1 = close.shift(1)
    close_prevk = close.shift(k)
    ret_k = close_prev1 / close_prevk - 1.0

    # Rango agregado de esas mismas k barras previas (usa solo datos hasta i-1).
    high_roll = high.shift(1).rolling(window=k, min_periods=k).max()
    low_roll = low.shift(1).rolling(window=k, min_periods=k).min()
    rango_k = high_roll - low_roll
    min_k = low_roll

    # Mediana móvil del rango de las últimas ventana_mediana observaciones de rango_k (causal).
    mediana_rango = rango_k.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()

    out = pd.DataFrame(
        {
            "ret_k": ret_k,
            "rango_k": rango_k,
            "min_k": min_k,
            "mediana_rango": mediana_rango,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio, k, hold_bars, factor_rango, ventana_mediana):
    ind = indicators(df, hora_inicio, k, hold_bars, factor_rango, ventana_mediana)

    ret_k = ind["ret_k"]
    rango_k = ind["rango_k"]
    min_k = ind["min_k"]
    mediana_rango = ind["mediana_rango"]

    hour = df.index.hour
    minute = df.index.minute

    cond_hora = (hour == hora_inicio) & (minute == 0)
    cond_datos = ret_k.notna() & rango_k.notna() & mediana_rango.notna()
    cond_impulso = ret_k > 0.0
    cond_no_agotado = rango_k < (mediana_rango * factor_rango)

    entry_signal = (cond_hora & cond_datos & cond_impulso & cond_no_agotado).to_numpy()

    n = len(df)
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    min_k_arr = min_k.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    position_end_idx = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            if low_arr[i] < stop_level:
                exits[i] = True
                in_position = False
                continue
            if i >= position_end_idx:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and entry_signal[i]:
            entries[i] = True
            in_position = True
            stop_level = min_k_arr[i]
            position_end_idx = i + hold_bars

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits