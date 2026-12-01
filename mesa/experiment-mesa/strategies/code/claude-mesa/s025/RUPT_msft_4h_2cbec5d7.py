import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "step_pct": (0.003, 0.03, "float"),
    "buf_atr": (0.0, 0.5, "float"),
    "h": (1, 3, "int"),
}


def _session_close_16(df):
    # Serie de cierres de sesion valida (hour==16), propagada hacia
    # adelante sin usar informacion futura (ffill solo mira hacia atras).
    is_16 = df.index.hour == 16
    c16 = df["close"].where(is_16)
    c16_ffill = c16.ffill()
    return is_16, c16_ffill


def indicators(df, step_pct, buf_atr, h):
    is_16, c16_ffill = _session_close_16(df)

    # c_prev: el cierre de la barra hour=16 de la sesion anterior a la actual.
    # Se obtiene desplazando una posicion la serie ya propagada de cierres 16h,
    # tomada SOLO en las filas que son hour=16 (para que "anterior" tenga sentido
    # de sesion a sesion), luego reindexado/ffill al resto de barras sin mirar futuro.
    c16_only = df["close"].where(is_16)
    c_prev_at_16 = c16_only.shift(1)
    c_prev = c_prev_at_16.ffill()

    S = step_pct * c_prev
    # Nivel redondo inmediatamente superior a c_prev
    L = np.ceil(c_prev / S) * S

    # ATR(14) calculado sobre barras diarias de sesion (True Range intradiario
    # por barra, suavizado), usando solo datos pasados.
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["c_prev"] = c_prev
    out["S"] = S
    out["L"] = L
    out["atr"] = atr
    out["buffer"] = buf_atr * atr
    out["level_plus_buffer"] = L + buf_atr * atr
    out["target"] = L + S
    out["fresh"] = c_prev < L
    out["is_valid_bar"] = is_16
    return out


def generate_signals(df, step_pct, buf_atr, h):
    ind = indicators(df, step_pct, buf_atr, h)
    is_16 = ind["is_valid_bar"]

    L = ind["L"]
    S = ind["S"]
    fresh = ind["fresh"]
    entry_threshold = ind["level_plus_buffer"]
    target = ind["target"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    active_L = np.nan
    active_target = np.nan

    valid_idx = np.flatnonzero(is_16.values)

    for i in valid_idx:
        c = close.iloc[i]

        if in_position:
            bars_held += 1
            lost = c < active_L
            reached = c >= active_target
            timeout = bars_held >= h
            if lost or reached or timeout:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                active_L = np.nan
                active_target = np.nan
            continue

        # Solo intentar entrada si no hay posicion abierta
        lvl = L.iloc[i]
        s_val = S.iloc[i]
        thr = entry_threshold.iloc[i]
        is_fresh = fresh.iloc[i]

        if (
            not np.isnan(lvl)
            and not np.isnan(s_val)
            and not np.isnan(thr)
            and bool(is_fresh)
            and c > thr
        ):
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            active_L = lvl
            active_target = lvl + s_val

    return entries, exits