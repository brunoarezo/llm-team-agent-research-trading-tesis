import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (60, 300, "int"),
    "z_in": (1.3, 2.6, "float"),
    "z_exit": (0.0, 0.9, "float"),
    "z_stop": (3.0, 4.5, "float"),
    "max_hold": (20, 120, "int"),
}

# Constantes internas de diseño (no son parámetros libres de optimización):
# ventana de "recencia" de la dislocación y tolerancia a deriva estructural,
# ambas expresadas como múltiplos de z_win para escalar con la ventana.
_RECENT_FRAC = 0.15   # fracción de z_win usada como ventana de recencia
_DRIFT_MAX = 0.6      # tolerancia de deriva estructural, en unidades de s


def _compute_z(df_a, df_b, z_win):
    r = np.log(df_a["close"]) - np.log(df_b["close"])
    m = r.rolling(z_win, min_periods=z_win).mean()
    s = r.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (r - m) / s
    m_long = r.rolling(4 * z_win, min_periods=4 * z_win).mean()
    return r, m, s, m_long, z


def indicators(df_a, df_b, z_win, z_in, z_exit, z_stop, max_hold):
    r, m, s, m_long, z = _compute_z(df_a, df_b, z_win)
    drift = (m - m_long).abs() / s

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["mean"] = m
    out["std"] = s
    out["mean_long"] = m_long
    out["zscore"] = z
    out["drift_norm"] = drift
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_exit, z_stop, max_hold):
    r, m, s, m_long, z = _compute_z(df_a, df_b, z_win)
    drift = (m - m_long).abs() / s

    recent_win = max(2, int(round(_RECENT_FRAC * z_win)))

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    drift_vals = drift.to_numpy()
    valid = ~np.isnan(z_vals) & ~np.isnan(drift_vals)

    # Condición de "dislocación reciente": en alguna de las últimas recent_win
    # barras (excluyendo la actual) z estuvo dentro de la mitad del umbral de
    # entrada, en cada dirección respectivamente.
    was_near_zero_pos = pd.Series(z_vals, index=df_a.index).rolling(
        recent_win, min_periods=1
    ).apply(lambda w: np.any(w[:-1] > -z_in / 2.0) if len(w) > 1 else False, raw=True)
    was_near_zero_neg = pd.Series(z_vals, index=df_a.index).rolling(
        recent_win, min_periods=1
    ).apply(lambda w: np.any(w[:-1] < z_in / 2.0) if len(w) > 1 else False, raw=True)

    drift_ok = drift <= _DRIFT_MAX

    cheap = (z < -z_in) & was_near_zero_pos.astype(bool) & drift_ok & valid
    expensive = (z > z_in) & was_near_zero_neg.astype(bool) & drift_ok & valid

    in_long = False
    in_short = False
    hold_count = 0

    for i in range(n):
        if not valid[i]:
            if in_long:
                hold_count += 1
            if in_short:
                hold_count += 1
            continue

        zi = z_vals[i]

        if in_long:
            hold_count += 1
            exit_cond = (zi > -z_exit) or (zi < -z_stop) or (hold_count >= max_hold)
            if exit_cond:
                exits_long.iloc[i] = True
                in_long = False
                hold_count = 0
        elif in_short:
            hold_count += 1
            exit_cond = (zi < z_exit) or (zi > z_stop) or (hold_count >= max_hold)
            if exit_cond:
                exits_short.iloc[i] = True
                in_short = False
                hold_count = 0

        if not in_long and not in_short:
            if cheap.iloc[i]:
                entries_long.iloc[i] = True
                in_long = True
                hold_count = 0
            elif expensive.iloc[i]:
                entries_short.iloc[i] = True
                in_short = True
                hold_count = 0

    return entries_long, exits_long, entries_short, exits_short