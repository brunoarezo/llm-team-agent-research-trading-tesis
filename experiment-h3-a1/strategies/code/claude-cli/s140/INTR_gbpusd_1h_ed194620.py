import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_london": (5, 10, "int"),
    "hour_exit": (11, 20, "int"),
    "drop_k": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (2, 12, "int"),
}


def _session_id(index):
    # Identificador de día de negociación (fecha calendario de cada barra).
    return index.normalize()


def indicators(df, hour_london, hour_exit, drop_k, n_atr, hold_max):
    idx = df.index
    session = _session_id(idx)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Apertura del día de negociación: primer 'open' visto en cada sesión.
    day_open = open_.groupby(session).transform("first")

    # Rango verdadero por barra, para construir un ATR intradía sin usar
    # información futura (solo datos hasta la barra actual).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_pct = atr / close

    hour = idx.hour
    is_pre_london = hour < hour_london

    # ret_noche: recorrido desde la apertura del día hasta la última barra
    # cerrada antes de hour_london. Se calcula sobre TODAS las barras
    # nocturnas (causal); luego se propaga hacia adelante dentro del día
    # para quedar fijo desde la apertura de Londres en adelante.
    ret_noche_raw = close / day_open - 1.0
    ret_noche_pre = ret_noche_raw.where(is_pre_london)
    # último valor nocturno conocido, propagado sin mirar al futuro
    ret_noche_ffill = ret_noche_pre.groupby(session).ffill()

    z_noche = ret_noche_ffill / atr_pct

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "atr_pct": atr_pct,
            "ret_noche": ret_noche_ffill,
            "z_noche": z_noche,
            "hour": pd.Series(hour, index=idx),
        },
        index=idx,
    )
    return out


def generate_signals(df, hour_london, hour_exit, drop_k, n_atr, hold_max):
    ind = indicators(df, hour_london, hour_exit, drop_k, n_atr, hold_max)

    idx = df.index
    session = _session_id(idx)
    hour = ind["hour"]
    z_noche = ind["z_noche"]

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Primera barra del día cuyo timestamp sea >= hour_london.
    is_london_open_bar = (hour >= hour_london) & (
        hour.groupby(session).transform(lambda s: s.shift(1).fillna(-1)) < hour_london
    )

    # Condición de entrada: barra de apertura de Londres con z_noche muy negativo.
    entry_condition = is_london_open_bar & (z_noche < -drop_k) & z_noche.notna()

    # Barra de salida por reloj: primera barra del día con hour >= hour_exit.
    is_exit_hour_bar = (hour >= hour_exit) & (
        hour.groupby(session).transform(lambda s: s.shift(1).fillna(-1)) < hour_exit
    )

    in_position = False
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if entry_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            bars_held = i - entry_pos
            same_session = session[i] == session[entry_pos]
            hit_exit_hour = same_session and is_exit_hour_bar.iloc[i]
            hit_max_hold = bars_held >= hold_max
            # cambio de sesión de negociación (por si el día no alcanzó hour_exit)
            session_changed = not same_session

            if hit_exit_hour or hit_max_hold or session_changed:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1

    return entries, exits