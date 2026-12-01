import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "d": (0.15, 1.40, "float"),
    "hold": (20, 85, "int"),
}


def indicators(df, n, d, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr50 = tr.rolling(50).mean()

    # techo_corto: maximo de close de las n barras cerradas ANTERIORES a t
    # (no incluye t). shift(1) desplaza la ventana para dejar fuera la barra actual.
    techo_corto = close.shift(1).rolling(n).max()

    # techo_viejo: maximo de close del bloque disjunto inmediatamente anterior,
    # de t-2n a t-n-1
    techo_viejo = close.shift(1 + n).rolling(n).max()

    slope = techo_viejo - techo_corto

    out = pd.DataFrame(index=df.index)
    out["techo_corto"] = techo_corto
    out["techo_viejo"] = techo_viejo
    out["atr50"] = atr50
    out["slope"] = slope
    out["slope_atr"] = slope / atr50
    out["breakout"] = close - techo_corto
    return out


def generate_signals(df, n, d, hold):
    close = df["close"]
    ind = indicators(df, n, d, hold)

    techo_corto = ind["techo_corto"]
    atr50 = ind["atr50"]
    slope = ind["slope"]

    # Hora de broker: para aplicar la regla de medianoche necesitamos
    # saber si una barra cae en 00:00.
    hours = pd.Series(df.index.hour, index=df.index)
    is_midnight = hours == 0

    valid = techo_corto.notna() & slope.notna() & atr50.notna()
    raw_signal = valid & (close > techo_corto) & (slope >= d * atr50)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    i = 0
    while i < n_bars:
        if not in_position:
            if raw_signal.iloc[i]:
                exec_i = i
                # REGLA DE MEDIANOCHE EN LA ENTRADA
                if is_midnight.iloc[i]:
                    nxt = i + 1
                    if nxt < n_bars:
                        # se ejecuta al cierre de la barra de 04:00 siguiente,
                        # se descarta si alli el cierre ya no supera techo_corto
                        if close.iloc[nxt] > techo_corto.iloc[i]:
                            exec_i = nxt
                        else:
                            exec_i = -1
                    else:
                        exec_i = -1

                if exec_i != -1:
                    entries.iloc[exec_i] = True
                    in_position = True
                    entry_idx = exec_i
                    i = exec_i
        else:
            target_i = entry_idx + hold
            if target_i < n_bars:
                exit_i = target_i
                # REGLA DE MEDIANOCHE EN LA SALIDA
                if is_midnight.iloc[exit_i]:
                    nxt = exit_i + 1
                    if nxt < n_bars:
                        exit_i = nxt
                    else:
                        exit_i = -1

                if exit_i != -1:
                    exits.iloc[exit_i] = True
                    in_position = False
                    i = exit_i
                else:
                    # no hay barra siguiente disponible para cerrar
                    i = n_bars
            else:
                i = n_bars
        i += 1

    return entries, exits