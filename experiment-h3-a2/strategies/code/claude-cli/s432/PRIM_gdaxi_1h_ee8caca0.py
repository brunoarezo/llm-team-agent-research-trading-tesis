import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura": (5, 11, "int"),
    "hora_cierre": (14, 18, "int"),
    "umbral_debil": (0.0, 1.0, "float"),
    "atr_len": (24, 400, "int"),
    "max_hold": (10, 24, "int"),
}


def indicators(df, hora_apertura, hora_cierre, umbral_debil, atr_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    hour = df.index.hour
    day = df.index.normalize()

    # True range / ATR usando solo info pasada (shift(1) sobre el cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # Bloque de sesion de contado definido solo por la hora de inicio de la
    # propia barra (dato conocido en el momento de la barra, sin mirar vecinos)
    is_session = pd.Series(
        (hour >= hora_apertura) & (hour < hora_cierre), index=df.index
    )
    # primera barra de la sesion de contado del dia (hora de apertura exacta)
    is_session_open_bar = pd.Series(hour == hora_apertura, index=df.index)
    # ultima barra de la sesion de contado del dia (hora de cierre - 1)
    is_last_session_bar = pd.Series(hour == (hora_cierre - 1), index=df.index)

    # Apertura de la sesion del dia: se fija en la barra de apertura y se
    # propaga hacia adelante dentro del mismo dia (solo con informacion ya
    # conocida hasta ese punto, nunca con datos futuros)
    session_open_raw = open_.where(is_session_open_bar)
    session_open = session_open_raw.groupby(day).apply(lambda s: s.ffill())
    session_open.index = df.index

    # Retorno de la sesion de contado medido en el cierre de cada barra,
    # relevante solo cuando is_last_session_bar es True
    session_return = close / session_open - 1.0

    price_safe = close.replace(0.0, np.nan)
    threshold_level = umbral_debil * (atr / price_safe)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["atr"] = atr
    out["is_session"] = is_session.astype(float)
    out["is_session_open_bar"] = is_session_open_bar.astype(float)
    out["is_last_session_bar"] = is_last_session_bar.astype(float)
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["threshold_level"] = threshold_level
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_debil, atr_len, max_hold):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_debil, atr_len, max_hold)

    is_session_open_bar = ind["is_session_open_bar"].astype(bool).to_numpy()
    is_last_session_bar = ind["is_last_session_bar"].astype(bool).to_numpy()
    session_return = ind["session_return"].to_numpy()
    threshold_level = ind["threshold_level"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond = is_last_session_bar & (session_return < -threshold_level)
    entry_cond = np.where(np.isnan(session_return) | np.isnan(threshold_level), False, entry_cond)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if is_session_open_bar[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits