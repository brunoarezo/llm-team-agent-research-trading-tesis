import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ventana": (8, 30, "int"),
    "umbral_entrada": (0.55, 0.9, "float"),
    "hold_min": (1, 8, "int"),
}


def indicators(df, n_ventana, umbral_entrada, hold_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Hora del broker: se asume disponible en el índice de fecha/hora.
    hora_broker = pd.Series(df.index.hour, index=df.index)

    # Punto medio de la barra anterior (solo información pasada).
    midpoint_prev = (high.shift(1) + low.shift(1)) / 2.0

    # Binario de aceptación: close actual por encima del punto medio previo.
    b = (close > midpoint_prev).astype(float)
    # Empates (close == midpoint_prev) y NaN (primera barra) quedan en 0.
    b = b.where(close.notna() & midpoint_prev.notna(), 0.0)
    b.iloc[0] = 0.0

    # Neutralizar el parón de mantenimiento: si la barra previa (i-1) cae en
    # hora del broker 0, b[i] se fuerza a 0 (no cuenta como aceptación).
    hora_broker_prev = hora_broker.shift(1)
    b = b.where(hora_broker_prev != 0, 0.0)
    b.iloc[0] = 0.0

    # Cuota de aceptaciones: ventana de n_ventana barras que INCLUYE la barra
    # actual, denominador fijo n_ventana. Sin señal antes del índice n_ventana-1.
    cuota = b.rolling(window=n_ventana, min_periods=n_ventana).sum() / float(n_ventana)

    out = pd.DataFrame(index=df.index)
    out["midpoint_prev"] = midpoint_prev
    out["hora_broker"] = hora_broker
    out["b"] = b
    out["cuota"] = cuota
    return out


def generate_signals(df, n_ventana, umbral_entrada, hold_min):
    ind = indicators(df, n_ventana, umbral_entrada, hold_min)
    cuota = ind["cuota"].to_numpy()
    hora_broker = ind["hora_broker"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    UMBRAL_SALIDA = 0.38
    COLCHON_FIJO = 24  # hold_max = hold_min + 24, fijo en el texto, no parámetro libre
    hold_max = hold_min + COLCHON_FIJO

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        hb = hora_broker[i]
        c = cuota[i]
        c_valid = not np.isnan(c)

        if in_position:
            bars_held = i - entry_idx

            if pending_exit:
                # Salida disparada en una barra anterior pero diferida porque
                # caía en hora del broker 0; el contador no se reinicia.
                if hb != 0:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_idx = -1
                continue

            if bars_held < hold_min:
                continue

            trigger = (c_valid and c <= UMBRAL_SALIDA) or (bars_held >= hold_max)
            if trigger:
                if hb != 0:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    pending_exit = True
        else:
            if (
                i >= n_ventana - 1
                and c_valid
                and c >= umbral_entrada
                and hb != 0
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits