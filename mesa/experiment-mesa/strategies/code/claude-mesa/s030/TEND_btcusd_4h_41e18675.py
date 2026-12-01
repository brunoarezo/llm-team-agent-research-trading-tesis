import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (12, 120, "int"),
    "M": (4, 40, "int"),
    "g": (0.05, 1.0, "float"),
    "H": (10, 60, "int"),
}


def indicators(df, N, M, g, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    suelo = low.rolling(N).min()
    techo = high.rolling(N).max()
    medio = (suelo + techo) / 2.0

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    suelo_prev_M = suelo.shift(M)
    ascenso = (suelo - suelo_prev_M) / atr

    salida_min_cierres_M = close.rolling(M).min()

    out = pd.DataFrame(index=df.index)
    out["suelo"] = suelo
    out["techo"] = techo
    out["medio"] = medio
    out["atr"] = atr
    out["ascenso"] = ascenso
    out["salida_min_cierres_M"] = salida_min_cierres_M
    return out


def generate_signals(df, N, M, g, H):
    close = df["close"]
    ind = indicators(df, N, M, g, H)

    suelo = ind["suelo"]
    medio = ind["medio"]
    ascenso = ind["ascenso"]
    salida_min_cierres_M = ind["salida_min_cierres_M"]

    hora = pd.Series(df.index, index=df.index).dt.hour
    es_medianoche = (hora == 0)

    cond_ascenso = ascenso >= g
    cond_medio = close > medio
    cond_hora = ~es_medianoche

    entry_raw = (cond_ascenso & cond_medio & cond_hora).fillna(False)
    # Las señales en barra de medianoche se descartan (no se posponen)
    entries = entry_raw & cond_hora

    cond_a = close < suelo
    cond_b = close < salida_min_cierres_M
    exit_raw = (cond_a | cond_b).fillna(False)

    n = len(df)
    exit_vals = exit_raw.to_numpy()
    midnight_vals = es_medianoche.to_numpy()
    exit_final = np.zeros(n, dtype=bool)

    pending = False
    for i in range(n):
        trigger = pending or exit_vals[i]
        pending = False
        if trigger:
            if midnight_vals[i]:
                pending = True
            else:
                exit_final[i] = True

    exits_criteria = pd.Series(exit_final, index=df.index)

    # Tope duro de tenencia H, simulando el conteo de barras desde la entrada
    exits_hold = pd.Series(False, index=df.index)
    entries_vals = entries.to_numpy()
    hold_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0
    exit_crit_vals = exits_criteria.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_crit_vals[i]:
                in_position = False
                bars_held = 0
            elif bars_held >= H:
                if midnight_vals[i]:
                    # se traslada: se mantiene abierta una barra mas, se evalua de nuevo
                    pass
                else:
                    hold_arr[i] = True
                    in_position = False
                    bars_held = 0
        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits_hold = pd.Series(hold_arr, index=df.index)
    exits = (exits_criteria | exits_hold).fillna(False)

    return entries, exits