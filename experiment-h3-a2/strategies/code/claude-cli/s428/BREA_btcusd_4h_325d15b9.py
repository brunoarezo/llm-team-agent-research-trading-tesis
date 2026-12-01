import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_barras": (10, 50, "int"),
    "ventana_reintento": (1, 10, "int"),
    "invalidacion_atr": (0.5, 3.0, "float"),
    "hold_barras": (3, 30, "int"),
}


def indicators(df, canal_barras, ventana_reintento, invalidacion_atr, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Nivel: maximo de los highs de las ultimas canal_barras barras,
    # excluyendo la barra actual (solo informacion ya cerrada).
    nivel = high.rolling(canal_barras, min_periods=canal_barras).max().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["atr"] = atr
    return out


def generate_signals(df, canal_barras, ventana_reintento, invalidacion_atr, hold_barras):
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    ind = indicators(df, canal_barras, ventana_reintento, invalidacion_atr, hold_barras)
    nivel = ind["nivel"].to_numpy()
    atr = ind["atr"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Estado de busqueda de intento fallido / reintento
    t0 = -1
    nivel_t0 = np.nan
    atr_t0 = np.nan

    # Estado de posicion abierta
    in_position = False
    entry_idx = -1
    trade_level = np.nan

    for t in range(n):
        if np.isnan(nivel[t]):
            continue

        if in_position:
            barras_en_posicion = t - entry_idx
            if close[t] < trade_level:
                exits[t] = True
                in_position = False
                entry_idx = -1
                trade_level = np.nan
            elif barras_en_posicion >= hold_barras:
                exits[t] = True
                in_position = False
                entry_idx = -1
                trade_level = np.nan
            # mientras hay posicion abierta no se buscan nuevas senales
            continue

        # No hay posicion abierta: buscar intento fallido o gestionar el activo
        if t0 >= 0:
            edad = t - t0
            # Chequeo de invalidacion por caida fuerte respecto al nivel
            if not np.isnan(atr_t0) and close[t] < (nivel_t0 - invalidacion_atr * atr_t0):
                t0 = -1
                nivel_t0 = np.nan
                atr_t0 = np.nan
            elif edad >= 1 and edad <= ventana_reintento and close[t] > nivel_t0:
                # Cierre efectivo por encima del mismo nivel que fallo: entrada
                entries[t] = True
                in_position = True
                entry_idx = t
                trade_level = nivel_t0
                t0 = -1
                nivel_t0 = np.nan
                atr_t0 = np.nan
                continue
            elif edad >= ventana_reintento:
                # La señal caduco, se recalcula el nivel
                t0 = -1
                nivel_t0 = np.nan
                atr_t0 = np.nan

        if t0 < 0:
            # Buscar un nuevo intento fallido en la barra actual
            if high[t] > nivel[t] and close[t] <= nivel[t]:
                t0 = t
                nivel_t0 = nivel[t]
                atr_t0 = atr[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits