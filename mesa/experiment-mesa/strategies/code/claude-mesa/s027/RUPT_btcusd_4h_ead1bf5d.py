import pandas as pd
import numpy as np

PARAM_SPACE = {
    "b": (0.05, 1.0, "float"),
    "n_hi": (40, 220, "int"),
    "hold": (5, 30, "int"),
}

A_WINDOW = 50
S_WINDOW = 18
MAX_HOLD_CAP = 24


def indicators(df, b, n_hi, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # C: maximo rodante de maximos de las n_hi barras previas, congelado en t
    # (no incluye la barra actual)
    roll_max_high = high.rolling(window=n_hi, min_periods=n_hi).max()
    C = roll_max_high.shift(1)

    # A: media de rango (high-low) sobre ventana CONSTANTE de 50 barras previas
    rango = high - low
    A = rango.rolling(window=A_WINDOW, min_periods=A_WINDOW).mean().shift(1)

    # Umbral de ruptura
    umbral = C + b * A

    # S: minimo rodante de minimos sobre ventana CONSTANTE de 18 barras,
    # incluye la barra actual (t-17 .. t)
    S = low.rolling(window=S_WINDOW, min_periods=S_WINDOW).min()

    # Hora del indice (para excluir 00:00 y 20:00 como barras de decision)
    hora = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["C"] = C
    out["A"] = A
    out["umbral"] = umbral
    out["S"] = S
    out["hora"] = hora
    out["close"] = close
    return out


def generate_signals(df, b, n_hi, hold):
    ind = indicators(df, b, n_hi, hold)
    close = df["close"]
    n = len(df)

    hora = ind["hora"].values
    umbral = ind["umbral"].values
    S = ind["S"].values
    c = close.values

    # Barra de decision valida: horas 4, 8, 12, 16 (excluye 0 y 20)
    hora_valida = np.isin(hora, [4, 8, 12, 16])

    señal_ruptura = (c > umbral) & hora_valida & ~np.isnan(umbral)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    nivel_S = np.nan
    barras_en_posicion = 0
    tope_hold = min(hold, MAX_HOLD_CAP)

    for t in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_stop = c[t] < nivel_S
            salida_por_tiempo = barras_en_posicion >= tope_hold
            if salida_por_stop or salida_por_tiempo:
                exits[t] = True
                en_posicion = False
                nivel_S = np.nan
                barras_en_posicion = 0
            continue

        if señal_ruptura[t] and not np.isnan(S[t]):
            entries[t] = True
            en_posicion = True
            nivel_S = S[t]
            barras_en_posicion = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s