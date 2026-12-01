import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (10, 80, "int"),
    "retest_bars": (2, 15, "int"),
    "retest_tol": (0.0, 0.01, "float"),
    "fail_tol": (0.002, 0.02, "float"),
    "max_hold_bars": (4, 30, "int"),
}


def indicators(df, lookback_bars, retest_bars, retest_tol, fail_tol, max_hold_bars):
    close = df["close"]
    low = df["low"]

    # Nivel de ruptura: máximo de las `lookback_bars` barras PREVIAS (sin incluir la actual)
    level = close.shift(1).rolling(lookback_bars, min_periods=lookback_bars).max()

    broke_out = close > level
    retest_zone_low = level * (1.0 + retest_tol)
    fail_level = level * (1.0 - fail_tol)

    touched_level = low <= retest_zone_low
    closed_above = close > level
    closed_below_fail = close < fail_level

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["broke_out"] = broke_out.astype(float)
    out["touched_level"] = touched_level.astype(float)
    out["closed_above"] = closed_above.astype(float)
    out["closed_below_fail"] = closed_below_fail.astype(float)
    return out


def generate_signals(df, lookback_bars, retest_bars, retest_tol, fail_tol, max_hold_bars):
    close = df["close"].values
    low = df["low"].values
    n = len(df)

    ind = indicators(df, lookback_bars, retest_bars, retest_tol, fail_tol, max_hold_bars)
    level = ind["level"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    position_level = np.nan

    # Estado de "esperando retest" tras una ruptura detectada
    pending_breakout_idx = -1
    pending_level = np.nan
    touched_in_window = False

    for i in range(n):
        lvl = level[i]

        if in_position:
            bars_held = i - entry_idx
            if close[i] < position_level:
                exits[i] = True
                in_position = False
                entry_idx = -1
                position_level = np.nan
            elif bars_held >= max_hold_bars:
                exits[i] = True
                in_position = False
                entry_idx = -1
                position_level = np.nan
            continue

        # Gestionar señal pendiente de retest (si existe y no ha vencido/fallado)
        if pending_breakout_idx >= 0:
            bars_since = i - pending_breakout_idx
            if bars_since > retest_bars:
                # ventana agotada, descartar
                pending_breakout_idx = -1
                pending_level = np.nan
                touched_in_window = False
            else:
                # Chequear fallo: cierre por debajo de fail_level antes de retest aceptado
                fail_lvl = pending_level * (1.0 - fail_tol)
                if close[i] < fail_lvl:
                    pending_breakout_idx = -1
                    pending_level = np.nan
                    touched_in_window = False
                else:
                    retest_tol_lvl = pending_level * (1.0 + retest_tol)
                    if low[i] <= retest_tol_lvl:
                        touched_in_window = True
                    if touched_in_window and close[i] > pending_level:
                        entries[i] = True
                        in_position = True
                        entry_idx = i
                        position_level = pending_level
                        pending_breakout_idx = -1
                        pending_level = np.nan
                        touched_in_window = False
                        continue

        # Si no estamos en posición ni en señal pendiente activa, buscar nueva ruptura
        if not in_position and pending_breakout_idx < 0:
            if not np.isnan(lvl) and close[i] > lvl:
                pending_breakout_idx = i
                pending_level = lvl
                touched_in_window = False

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)