import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_deriva": (40, 400, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "hold_max": (4, 40, "int"),
}


def _compute_z(df_a, df_b, ventana_deriva, ventana_z):
    # Todas las series se desplazan una barra antes de combinarse: nada
    # de lo usado en la barra t conoce el cierre de la propia barra t.
    close_a = df_a["close"].shift(1)
    close_b = df_b["close"].shift(1)

    s = np.log(close_a) - np.log(close_b)
    d = s.rolling(window=ventana_deriva, min_periods=ventana_deriva).mean()
    r = s - d
    sigma = r.rolling(window=ventana_z, min_periods=ventana_z).std()
    z = r / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    return s, d, r, z


def indicators(df_a, df_b, ventana_deriva, ventana_z, umbral_z, umbral_salida, hold_max):
    s, d, r, z = _compute_z(df_a, df_b, ventana_deriva, ventana_z)
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = s
    out["deriva"] = d
    out["residuo"] = r
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana_deriva, ventana_z, umbral_z, umbral_salida, hold_max):
    s, d, r, z = _compute_z(df_a, df_b, ventana_deriva, ventana_z)
    z_prev = z.shift(1)

    # Condiciones crudas (económicamente fundadas):
    # barato -> largo spread: z muy negativo y ya girando hacia el centro.
    raw_long = (z < -umbral_z) & (z > z_prev)
    # caro -> corto spread: z muy positivo y ya girando hacia el centro.
    raw_short = (z > umbral_z) & (z < z_prev)
    # salida por reversión al centro.
    exit_cond = z.abs() < umbral_salida

    raw_long = raw_long.fillna(False).to_numpy()
    raw_short = raw_short.fillna(False).to_numpy()
    exit_cond = exit_cond.fillna(False).to_numpy()

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    pos = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0
    hold_max_int = int(hold_max)

    for i in range(n):
        if pos == 0:
            if raw_long[i]:
                pos = 1
                bars_in_pos = 0
                entries_long[i] = True
            elif raw_short[i]:
                pos = -1
                bars_in_pos = 0
                entries_short[i] = True
        elif pos == 1:
            bars_in_pos += 1
            if exit_cond[i] or bars_in_pos >= hold_max_int:
                exits_long[i] = True
                pos = 0
                bars_in_pos = 0
        elif pos == -1:
            bars_in_pos += 1
            if exit_cond[i] or bars_in_pos >= hold_max_int:
                exits_short[i] = True
                pos = 0
                bars_in_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto