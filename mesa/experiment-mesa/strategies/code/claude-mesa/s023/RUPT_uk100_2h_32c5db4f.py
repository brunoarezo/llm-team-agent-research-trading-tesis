import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 36, "int"),
    "buf_bps": (3, 24, "float"),
    "hold_mult": (0.3, 1.5, "float"),
}

_ALLOWED_BROKER_HOURS = (10, 12, 14, 16)


def _allowed_hour_mask(df):
    hours = df.index.hour
    mask = np.zeros(len(df), dtype=bool)
    for h in _ALLOWED_BROKER_HOURS:
        mask |= (hours == h)
    return pd.Series(mask, index=df.index)


def indicators(df, w, buf_bps, hold_mult):
    w = int(round(w))

    # Techo rodante: maximo de los high de las w barras ANTERIORES,
    # sin incluir la barra en curso (shift(1) antes de rolling).
    rolling_ceiling = df["high"].shift(1).rolling(window=w, min_periods=w).max()

    # Umbral de ruptura en puntos basicos sobre el techo rodante.
    breakout_threshold = rolling_ceiling * (1.0 + buf_bps / 10000.0)

    # Umbral de fallo (vuelta por debajo del nivel roto menos el colchon).
    failure_threshold = rolling_ceiling * (1.0 - buf_bps / 10000.0)

    # Exceso del cierre sobre el umbral de ruptura, en puntos basicos (continuo).
    close = df["close"]
    excess_bps = (close - breakout_threshold) / breakout_threshold * 10000.0

    is_allowed_hour = _allowed_hour_mask(df)

    hold = min(int(round(hold_mult * w)), 36)

    out = pd.DataFrame(index=df.index)
    out["rolling_ceiling"] = rolling_ceiling
    out["breakout_threshold"] = breakout_threshold
    out["failure_threshold"] = failure_threshold
    out["excess_bps"] = excess_bps
    out["is_allowed_hour"] = is_allowed_hour.astype(float)
    out["hold_bars"] = float(hold)

    return out


def generate_signals(df, w, buf_bps, hold_mult):
    w = int(round(w))
    hold = min(int(round(hold_mult * w)), 36)

    ind = indicators(df, w, buf_bps, hold_mult)
    rolling_ceiling = ind["rolling_ceiling"]
    breakout_threshold = ind["breakout_threshold"]
    failure_threshold = ind["failure_threshold"]
    is_allowed_hour = _allowed_hour_mask(df)

    close = df["close"]
    n = len(df)

    valid = rolling_ceiling.notna()

    # Condicion de ruptura: cierre supera el techo rodante en al menos buf_bps.
    breakout_cond = (close > breakout_threshold) & valid & is_allowed_hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    allowed_idx = np.flatnonzero(is_allowed_hour.to_numpy())

    in_position = False
    entry_pos = -1
    pending_fail = False  # condicion de fallo detectada, pendiente de ejecutar en la proxima barra permitida

    breakout_arr = breakout_cond.to_numpy()
    failure_level = failure_threshold.to_numpy()
    close_arr = close.to_numpy()
    valid_arr = valid.to_numpy()
    allowed_arr = is_allowed_hour.to_numpy()

    for i in range(n):
        # Primero: si hay posicion abierta, evaluar condiciones de salida
        # (la condicion se puede detectar en cualquier barra, pero se
        # ejecuta SOLO al cierre de una barra del conjunto horario permitido).
        if in_position:
            bars_since_entry = i - entry_pos

            # Deteccion de fallo (rama b): puede ocurrir en cualquier barra.
            if valid_arr[i] and not np.isnan(failure_level[i]) and close_arr[i] < failure_level[i]:
                pending_fail = True

            time_stop_due = bars_since_entry >= hold

            if allowed_arr[i] and (pending_fail or time_stop_due):
                exits.iloc[i] = True
                in_position = False
                pending_fail = False
                entry_pos = -1
                # no se abre nueva posicion en la misma barra de salida
                continue

        # Entradas: solo si no hay posicion abierta y estamos en barra permitida.
        if not in_position:
            if breakout_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                pending_fail = False

    return entries, exits