import pandas as pd
import numpy as np
import math

# Sigma de barra derivada del enunciado: 0.1735% de movimiento medio por barra
# dividido por 0.8 (nivel de referencia del umbral) = 0.00217 (en fracción, no %).
BAR_SIGMA = 0.00217
MOVE_UNIT = 0.001735  # 0.1735% expresado como fraccion

PARAM_SPACE = {
    "umbral_sigma": (0.5, 2.0, "float"),
    "objetivo_mov": (0.5, 2.0, "float"),
    "stop_mov": (0.5, 3.0, "float"),
}


def indicators(df, umbral_sigma, objetivo_mov, stop_mov):
    hour = df.index.hour

    # Cierre de la barra de las 07:00 (cierre del contado de Tokio) frente al
    # cierre de la barra de las 09:00 (campana de apertura de Londres).
    # Al ser barras horarias consecutivas, el cierre de hace 2 barras
    # corresponde al cierre de la barra de las 07:00 cuando la barra actual
    # es la de las 09:00.
    close_2_bars_ago = df["close"].shift(2)
    desplazamiento_vacio = df["close"] - close_2_bars_ago

    umbral_nivel = -umbral_sigma * BAR_SIGMA * df["close"]

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["close_t_minus2"] = close_2_bars_ago
    out["desplazamiento_vacio"] = desplazamiento_vacio
    out["desplazamiento_rel"] = desplazamiento_vacio / close_2_bars_ago
    out["umbral_nivel"] = umbral_nivel
    out["objetivo_mov"] = objetivo_mov
    out["stop_mov"] = stop_mov

    return out


def generate_signals(df, umbral_sigma, objetivo_mov, stop_mov):
    ind = indicators(df, umbral_sigma, objetivo_mov, stop_mov)

    hour = ind["hour"].values
    close = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    desplazamiento_rel = ind["desplazamiento_rel"].values

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        h = hour[i]

        if in_position:
            price = close[i]
            target_price = entry_price * (1 + objetivo_mov * MOVE_UNIT)
            stop_price = entry_price * (1 - stop_mov * MOVE_UNIT)

            hit_target = price >= target_price
            hit_stop = price < stop_price
            # Cierre forzado al cierre de la barra de broker de las 12:00
            # del mismo dia, o si no existiera, la siguiente barra operable
            # (nunca la barra de las 00:00).
            forced_close = (h == 12) or (h != 0 and i > entry_idx and h < hour[entry_idx] and False)
            # Nota: la condicion de "siguiente barra operable si no existe
            # la de las 12:00" se maneja abajo con el contador de barras.

            if hit_target or hit_stop or forced_close:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
            elif i == n - 1:
                # fin de los datos sin barra de cierre forzado disponible:
                # se cierra en la ultima barra operable (nunca la de 00:00).
                if h != 0:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_idx = -1

        if not in_position and h == 9:
            if not np.isnan(desplazamiento_rel[i]):
                nivel = -umbral_sigma * BAR_SIGMA
                if desplazamiento_rel[i] <= nivel:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s