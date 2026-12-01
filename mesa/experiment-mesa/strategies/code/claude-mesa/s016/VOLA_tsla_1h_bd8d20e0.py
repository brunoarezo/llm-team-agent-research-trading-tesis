import numpy as np
import pandas as pd

PARAM_SPACE = {
    "kmax": (1.0, 2.5, "float"),
    "qtop": (0.3, 0.9, "float"),
    "n_atr": (20, 120, "int"),
    "hold": (1, 7, "int"),
}


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    rng = high - low

    # ATR_i = media de TR sobre las n_atr barras ANTERIORES a i (sin incluir i).
    # shift(1) desplaza hacia el pasado -> solo informacion ya cerrada.
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    # pos_i = posicion del cierre dentro del rango de la propia barra i (dato ya cerrado).
    pos = (close - low) / rng.replace(0.0, np.nan)
    pos = pos.where(rng > 0)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "pos": pos,
            "rng": rng,
        },
        index=df.index,
    )
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    ind = indicators(df, kmax, qtop, n_atr, hold)
    tr = ind["tr"]
    atr = ind["atr"]
    pos = ind["pos"]
    rng = ind["rng"]

    n = len(df)
    idx = df.index

    # Fecha de cada barra (solo pasado/presente de la propia barra, ninguna barra futura).
    dates = pd.Series(pd.DatetimeIndex(idx).date, index=idx)

    # Barra de las 00:00 del broker: nunca se opera (ni entrada ni salida).
    hours = pd.Series(pd.DatetimeIndex(idx).hour, index=idx)
    not_midnight = hours != 0

    valid = atr.notna() & pos.notna() & (rng > 0)

    # SENAL en la barra i (usa solo datos de la propia barra i y de las n_atr barras
    # anteriores a i -> estrictamente causal).
    base_signal = valid & (tr >= kmax * atr) & (pos >= qtop)

    # "Si la barra i es la ULTIMA de su fecha, la senal se descarta; si no, se entra
    # en i+1 solo si i+1 pertenece a la misma fecha."
    # Ambas condiciones son la MISMA condicion vista desde el lado de la barra de
    # entrada j = i+1: date_j == date_{i} = date_{j-1}. Esa comparacion usa
    # unicamente shift(1) (pasado), nunca shift(-1) ni agregados por grupo que
    # miren filas futuras dentro del mismo dia.
    prev_date = dates.shift(1)
    same_as_prev_date = (dates == prev_date) & prev_date.notna()
    signal_prev = base_signal.shift(1).fillna(False).astype(bool)

    entries_raw = (signal_prev & same_as_prev_date & not_midnight).to_numpy()
    dates_arr = dates.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    entry_date = None

    for i in range(n):
        if not in_pos:
            if entries_raw[i]:
                entries[i] = True
                in_pos = True
                entry_i = i
                entry_date = dates_arr[i]
            continue

        # Seguimos con posicion abierta desde una barra anterior.
        day_ended = dates_arr[i] != entry_date
        if day_ended:
            # La fecha ya cambio en la barra i: la barra i-1 fue la ULTIMA de la
            # jornada de entrada y ahi debia cerrarse (nunca se cruza el cierre
            # de sesion). Se marca retroactivamente sobre una barra PASADA (i-1)
            # usando la propia barra i, sin anticipar nada sobre barras futuras
            # de la jornada de entrada.
            if not exits[i - 1]:
                exits[i - 1] = True
            in_pos = False
            # La barra i queda libre para evaluar una nueva entrada en este mismo paso.
            if entries_raw[i]:
                entries[i] = True
                in_pos = True
                entry_i = i
                entry_date = dates_arr[i]
        else:
            hold_reached = (i - entry_i) >= hold
            if hold_reached:
                exits[i] = True
                in_pos = False

    # Si el historico termina con una posicion abierta, se liquida en la ultima barra.
    if in_pos and n > 0:
        exits[n - 1] = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits