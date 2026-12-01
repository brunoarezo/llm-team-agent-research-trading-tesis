import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "kmax": (1.0, 2.5, "float"),
    "qtop": (0.5, 0.85, "float"),
    "n_atr": (10, 60, "int"),
    "hold": (2, 12, "int"),
}

BROKER_SESSION_START = 15
BROKER_SESSION_END = 22
MIDNIGHT_HOUR = 0


def _broker_day(index):
    # Un "dia de broker" agrupa las barras de sesion [15..22] bajo la fecha
    # en la que arranca la sesion (floor por fecha calendario del índice).
    return index.floor("D")


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de las n_atr barras ANTERIORES, sin incluir la barra en curso.
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    rng = (high - low)
    pos = (close - low) / rng
    pos = pos.where(rng > 0)

    ratio_tr_atr = tr / atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "pos": pos,
            "ratio_tr_atr": ratio_tr_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    ind = indicators(df, kmax, qtop, n_atr, hold)
    tr = ind["tr"]
    atr = ind["atr"]
    pos = ind["pos"]

    n = len(df)
    idx = df.index

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    broker_day = _broker_day(idx)
    hours = idx.hour

    # Barra disparadora b: TR >= kmax*ATR y pos >= qtop, con ATR valido.
    triggers = (tr >= kmax * atr) & (pos >= qtop) & atr.notna() & pos.notna()

    in_position = False
    exit_i = -1
    i = 0
    tr_np = triggers.to_numpy()

    while i < n:
        if not in_position:
            if tr_np[i]:
                # Candidata de entrada: la barra inmediatamente siguiente a b.
                j = i + 1
                if j < n:
                    same_day = broker_day[j] == broker_day[i]
                    not_midnight = hours[j] != MIDNIGHT_HOUR
                    if same_day and not_midnight:
                        entries.iloc[j] = True
                        in_position = True

                        # Calcular salida: close tras `hold` barras desde la
                        # entrada, o cierre de la ultima barra del mismo dia
                        # de broker, lo que ocurra primero.
                        entry_day = broker_day[j]
                        target_k = j + hold
                        # Buscar la ultima barra del mismo dia de broker que j.
                        last_same_day = j
                        k = j
                        while k < n and broker_day[k] == entry_day:
                            last_same_day = k
                            k += 1

                        exit_candidate = min(target_k, last_same_day)
                        # Evitar salir justo en la barra de medianoche: si cae
                        # ahi, se usa la barra inmediatamente anterior.
                        if exit_candidate < n and hours[exit_candidate] == MIDNIGHT_HOUR:
                            exit_candidate -= 1
                        if exit_candidate < j:
                            exit_candidate = j

                        exit_i = exit_candidate
                        exits.iloc[exit_i] = True
                        i = j
                        continue
            i += 1
        else:
            if i >= exit_i:
                in_position = False
            i += 1

    return entries, exits