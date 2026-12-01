import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, k, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret = close.diff()  # variación absoluta de precio de la barra cerrada
    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng  # 0 = cierre en el mínimo, 1 = en el máximo

    bar_mid = (high + low) / 2.0

    is_panic = ((ret < -k * atr) & (close_pos_in_range <= 0.25)).astype(float)

    # Nivel de stop hipotético si esta barra fuese la barra de pánico:
    # se usa únicamente para exponer el valor continuo; el estado real de la
    # posición (qué barra de pánico originó el trade) se resuelve en
    # generate_signals con una máquina de estados explícita.
    hypothetical_stop = low - stop_k * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret": ret,
            "close_pos_in_range": close_pos_in_range,
            "bar_mid": bar_mid,
            "is_panic": is_panic,
            "hypothetical_stop": hypothetical_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k, hold_max, stop_k):
    ind = indicators(df, atr_n, k, hold_max, stop_k)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    is_panic = ind["is_panic"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)

    # Señal de entrada: barra de pánico ya cerrada (i-1), y la barra actual (i)
    # no hace un nuevo mínimo respecto de la barra de pánico y cierra por
    # encima del cierre de la barra de pánico. Solo usa datos de i-1 e i.
    for i in range(1, n):
        if not is_panic[i - 1]:
            continue
        if np.isnan(atr[i - 1]):
            continue
        panic_low = low[i - 1]
        panic_close = close[i - 1]
        if low[i] >= panic_low and close[i] > panic_close:
            entries[i] = True

    # Salidas: máquina de estados explícita porque el nivel objetivo (punto
    # medio de la barra de pánico), el stop (mínimo de pánico - stop_k*atr) y
    # el límite de barras dependen de CUÁL fue la barra de pánico que originó
    # la posición abierta, no solo de la barra actual.
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    panic_mid = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries[i]:
                panic_idx = i - 1
                panic_mid = (high[panic_idx] + low[panic_idx]) / 2.0
                stop_level = low[panic_idx] - stop_k * atr[panic_idx]
                entry_bar = i
                in_position = True
            continue

        # ya estamos en posición: evaluar condiciones de salida en esta barra
        hit_target = close[i] >= panic_mid
        hit_time = (i - entry_bar) >= hold_max
        hit_stop = close[i] < stop_level

        if hit_target or hit_time or hit_stop:
            exits[i] = True
            in_position = False
            entry_bar = -1
            panic_mid = np.nan
            stop_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits