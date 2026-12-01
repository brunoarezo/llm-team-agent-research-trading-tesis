import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.002, 0.015, "float"),
    "barras_hold": (2, 6, "int"),
}


def indicators(df, umbral_gap, barras_hold):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # fecha de cada barra para identificar la primera barra de cada sesión
    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = dates != dates.shift(1)
    is_first_bar.iloc[0] = True

    # close de la última barra de la sesión previa (shift(1) sobre close,
    # tomado únicamente cuando la barra actual es la primera del día)
    prev_session_close = close.shift(1)

    # hueco de apertura: solo tiene sentido en la primera barra de la sesión
    gap = open_ / prev_session_close - 1.0

    # posición del cierre dentro del rango de la barra (absorción)
    rango = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rango

    # ¿la primera barra cerró por encima de su propia apertura?
    body_up = close - open_

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap.where(is_first_bar)
    out["close_pos"] = close_pos.where(is_first_bar)
    out["body_up"] = body_up.where(is_first_bar)
    out["prev_session_close"] = prev_session_close
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, umbral_gap, barras_hold):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, umbral_gap, barras_hold)
    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    close_pos = ind["close_pos"]
    body_up = ind["body_up"]
    prev_session_close = ind["prev_session_close"]

    n = len(df)
    dates = pd.Series(df.index.date, index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # condición de patrón evaluada en la primera barra de cada sesión
    pattern_ok = (
        is_first_bar
        & (gap < -umbral_gap)
        & (body_up > 0.0)
        & (close_pos > 0.66)
    )

    pos_of_day = {}
    # precomputar índice de barra dentro de cada sesión
    day_start_idx = {}
    for i in range(n):
        d = dates.iloc[i]
        if d not in day_start_idx:
            day_start_idx[d] = i
        pos_of_day[i] = i - day_start_idx[d]

    i = 0
    while i < n:
        if pattern_ok.iloc[i]:
            entry_idx = i + 1
            # debe existir una segunda barra y pertenecer al mismo día
            if entry_idx < n and dates.iloc[entry_idx] == dates.iloc[i]:
                entries.iloc[entry_idx] = True

                # determinar el fin de la sesión (última barra con misma fecha)
                d = dates.iloc[entry_idx]
                j = entry_idx
                while j + 1 < n and dates.iloc[j + 1] == d:
                    j += 1
                last_bar_of_session = j

                target_exit = entry_idx + barras_hold
                exit_idx = min(target_exit, last_bar_of_session)

                prev_close_level = prev_session_close.iloc[entry_idx]

                placed = False
                for k in range(entry_idx, exit_idx + 1):
                    if k == entry_idx:
                        continue
                    # salida anticipada si el close recupera el nivel previo
                    if pd.notna(prev_close_level) and close.iloc[k] >= prev_close_level:
                        exits.iloc[k] = True
                        placed = True
                        break
                if not placed:
                    exits.iloc[exit_idx] = True
        i += 1

    return entries, exits