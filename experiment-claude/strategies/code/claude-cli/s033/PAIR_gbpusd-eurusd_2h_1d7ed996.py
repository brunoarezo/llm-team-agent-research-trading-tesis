import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_r": (5, 30, "int"),          # ventana de retorno log por pata
    "n_z": (20, 200, "int"),        # ventana para media/desv movil del spread
    "umbral_z": (1.0, 3.0, "float"),   # umbral de entrada en desviaciones
    "umbral_salida": (0.0, 1.5, "float"),  # umbral de reversion para salir
    "hold_max": (5, 60, "int"),     # barras maximas en posicion
}


def _compute_core(df_a, df_b, n_r, n_z):
    """Calcula retornos, spread y z-score sin usar informacion futura."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retornos log de n_r barras (usan solo datos hasta la barra actual)
    r1 = np.log(close_a / close_a.shift(n_r))
    r2 = np.log(close_b / close_b.shift(n_r))

    d = r1 - r2
    mean_d = d.rolling(window=n_z, min_periods=n_z).mean()
    std_d = d.rolling(window=n_z, min_periods=n_z).std()

    z = (d - mean_d) / std_d
    z = z.replace([np.inf, -np.inf], np.nan)

    return r1, r2, d, mean_d, std_d, z


def indicators(df_a, df_b, n_r, n_z, umbral_z, umbral_salida, hold_max):
    r1, r2, d, mean_d, std_d, z = _compute_core(df_a, df_b, n_r, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = r1
    out["r2"] = r2
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_r, n_z, umbral_z, umbral_salida, hold_max):
    idx = df_a.index
    r1, r2, d, mean_d, std_d, z = _compute_core(df_a, df_b, n_r, n_z)

    # Dislocacion por asimetria de magnitud: ambas patas se mueven en el
    # mismo sentido (mismo signo de retorno), no divergencia direccional.
    same_sign = (np.sign(r1) == np.sign(r2)) & (r1 != 0) & (r2 != 0)

    valid = z.notna() & same_sign

    raw_entry_long = valid & (z < -umbral_z)   # spread barato -> largo spread
    raw_entry_short = valid & (z > umbral_z)   # spread caro -> corto spread

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    rel_long = raw_entry_long.to_numpy()
    rel_short = raw_entry_short.to_numpy()

    state = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]

        if state == 0:
            if rel_long[i]:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif rel_short[i]:
                entries_short[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            reverted = (not math.isnan(zi)) and (abs(zi) < umbral_salida)
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits_long[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            reverted = (not math.isnan(zi)) and (abs(zi) < umbral_salida)
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits_short[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto