import numpy as np
import pandas as pd

PARAM_SPACE = {
    "anchor_lb": (720, 4320, "int"),   # media ancla: de ~1 a ~6 meses en barras de 1h
    "vol_lb": (24, 480, "int"),        # ventana de volatilidad realizada de la plata
    "g_entry": (1.0, 4.0, "float"),    # umbral de entrada del z-score normalizado por vol
    "g_exit": (0.1, 1.5, "float"),     # umbral de salida por reversión
    "hold_max": (24, 720, "int"),      # barras máximas en posición (salida temporal)
}


def _compute_g(df_a, df_b, anchor_lb, vol_lb):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    # Ancla de varios meses: media móvil larga del spread (contiene la deriva).
    m = s.rolling(window=anchor_lb, min_periods=anchor_lb).mean().shift(1)

    # Escala: volatilidad realizada de los retornos de la plata (pata dominante).
    ret_a = close_a.pct_change()
    v = ret_a.rolling(window=vol_lb, min_periods=vol_lb).std().shift(1)
    v = v.replace(0.0, np.nan)

    denom = v * np.sqrt(anchor_lb)
    g = (s - m) / denom

    return s, m, v, g


def indicators(df_a, df_b, anchor_lb, vol_lb, g_entry, g_exit, hold_max):
    s, m, v, g = _compute_g(df_a, df_b, anchor_lb, vol_lb)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["anchor_mean"] = m
    out["silver_vol"] = v
    out["g_score"] = g
    out["g_entry_threshold"] = float(g_entry)
    out["g_exit_threshold"] = float(g_exit)
    return out


def generate_signals(df_a, df_b, anchor_lb, vol_lb, g_entry, g_exit, hold_max):
    _, _, _, g = _compute_g(df_a, df_b, anchor_lb, vol_lb)

    idx = df_a.index
    n = len(idx)

    long_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    g_vals = g.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        gt = g_vals[i]
        if np.isnan(gt):
            continue

        if position == 0:
            if gt <= -g_entry:
                long_entry.iloc[i] = True
                position = 1
                bars_held = 0
            elif gt >= g_entry:
                short_entry.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            reverted = abs(gt) <= g_exit
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                if position == 1:
                    long_exit.iloc[i] = True
                else:
                    short_exit.iloc[i] = True
                position = 0
                bars_held = 0

    return long_entry, long_exit, short_entry, short_exit