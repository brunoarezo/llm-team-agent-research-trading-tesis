import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (15, 40, "int"),
    "c": (0.1, 0.5, "float"),
    "hold": (10, 40, "int"),
}


def indicators(df, k, c, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # suelo_j y techo_j y atr_j: calculados sobre las k barras cerradas
    # anteriores a j, sin incluir j (shift(1) antes de rolling)
    suelo = low.shift(1).rolling(window=k, min_periods=k).min()
    techo = high.shift(1).rolling(window=k, min_periods=k).max()
    atr = tr.shift(1).rolling(window=k, min_periods=k).mean()

    barrido = low < suelo
    nivel_entrada = suelo + c * atr

    out = pd.DataFrame(index=df.index)
    out["suelo"] = suelo
    out["techo"] = techo
    out["atr"] = atr
    out["barrido"] = barrido.astype(float)
    out["nivel_entrada"] = nivel_entrada
    return out


def generate_signals(df, k, c, hold):
    n = len(df)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, k, c, hold)
    suelo = ind["suelo"].to_numpy()
    techo = ind["techo"].to_numpy()
    atr = ind["atr"].to_numpy()
    barrido = ind["barrido"].to_numpy().astype(bool)
    close_arr = close.to_numpy()

    # hora de broker: se infiere del indice de tiempo (hora en horas, modulo 24)
    idx = df.index
    try:
        hours = idx.hour.to_numpy()
    except AttributeError:
        hours = np.zeros(n, dtype=int)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    objetivo_techo = np.nan

    for t in range(n):
        if in_position:
            # evaluar salida: hold barras desde entrada, o techo estructural alcanzado
            bars_since_entry = t - entry_idx
            objetivo_alcanzado = (not np.isnan(objetivo_techo)) and (close_arr[t] > objetivo_techo)
            tiempo_agotado = bars_since_entry >= hold

            if objetivo_alcanzado or tiempo_agotado:
                if hours[t] == 0:
                    # desplazar salida a la barra siguiente; marcar flag para salir en t+1
                    # se maneja con un estado pendiente
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    objetivo_techo = np.nan
                    continue

            # manejo de salida pendiente por hora 00 (se resuelve en la iteracion anterior)
            if 'pending_exit' in dir():
                pass

        # chequeo de entrada (solo si no hay posicion abierta tras el bloque anterior)
        if not in_position:
            if hours[t] != 0:
                # buscar barrido mas reciente en la ventana {t, t-1, t-2}
                mejor_j = -1
                for j in (t, t - 1, t - 2):
                    if j < 0:
                        continue
                    if barrido[j] and not np.isnan(suelo[j]) and not np.isnan(atr[j]):
                        if j > mejor_j:
                            mejor_j = j
                if mejor_j >= 0:
                    nivel = suelo[mejor_j] + c * atr[mejor_j]
                    if close_arr[t] > nivel:
                        entries[t] = True
                        in_position = True
                        entry_idx = t
                        objetivo_techo = techo[mejor_j]

    # segunda pasada para resolver correctamente el desplazamiento de salida en hora 00,
    # de forma explícita y sin depender de variables de control informales
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1
    objetivo_techo = np.nan
    exit_due = False  # salida que debe ejecutarse en cuanto hora != 00

    for t in range(n):
        if in_position:
            if exit_due:
                if hours[t] == 0:
                    pass  # seguir esperando a la siguiente barra
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    objetivo_techo = np.nan
                    exit_due = False
            else:
                bars_since_entry = t - entry_idx
                objetivo_alcanzado = (not np.isnan(objetivo_techo)) and (close_arr[t] > objetivo_techo)
                tiempo_agotado = bars_since_entry >= hold
                if objetivo_alcanzado or tiempo_agotado:
                    if hours[t] == 0:
                        exit_due = True
                    else:
                        exits[t] = True
                        in_position = False
                        entry_idx = -1
                        objetivo_techo = np.nan

        if not in_position:
            if hours[t] != 0:
                mejor_j = -1
                for j in (t, t - 1, t - 2):
                    if j < 0:
                        continue
                    if barrido[j] and not np.isnan(suelo[j]) and not np.isnan(atr[j]):
                        if j > mejor_j:
                            mejor_j = j
                if mejor_j >= 0:
                    nivel = suelo[mejor_j] + c * atr[mejor_j]
                    if close_arr[t] > nivel:
                        entries[t] = True
                        in_position = True
                        entry_idx = t
                        objetivo_techo = techo[mejor_j]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s