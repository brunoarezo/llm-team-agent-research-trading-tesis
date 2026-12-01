import pandas as pd
import numpy as np
import math

# Constantes de dominio (no son parámetros libres porque no se barren):
# hora de inicio de la ventana post-fixing de Londres y ventana de detección
# del "golpe" de desplazamiento reciente.
HORA_INICIO_FIXING = 16   # hora del índice (se asume la misma zona horaria en todo el histórico)
DESPL_BARRAS = 3          # barras hacia atrás para medir el desplazamiento reciente del spread

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (2, 20, "int"),
    "ventana_h": (1, 8, "int"),
}


def _construir_frame(df_a, df_b, lookback):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_index)
    close_b = df_b["close"].reindex(common_index)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(lookback, min_periods=lookback).mean()
    std_s = s.rolling(lookback, min_periods=lookback).std(ddof=0)
    std_s_safe = std_s.replace(0.0, np.nan)
    z = (s - mean_s) / std_s_safe

    d = s - s.shift(DESPL_BARRAS)
    abs_d = d.abs()
    d_med = abs_d.rolling(100, min_periods=100).median()

    hour = pd.Series(common_index.hour, index=common_index, dtype="float64")

    out = pd.DataFrame(
        {
            "s": s,
            "mean_s": mean_s,
            "std_s": std_s,
            "z": z,
            "d": d,
            "abs_d": abs_d,
            "d_med": d_med,
            "hour": hour,
        },
        index=common_index,
    )
    return out


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, ventana_h):
    return _construir_frame(df_a, df_b, lookback)


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, ventana_h):
    out = _construir_frame(df_a, df_b, lookback)
    n = len(out)

    # Copias explícitas y escribibles: evita el error de "read-only" que
    # aparece cuando se intenta escribir sobre arrays derivados de pandas
    # que comparten buffer de memoria (p.ej. .values sin copy).
    z = out["z"].to_numpy(dtype="float64", copy=True)
    abs_d = out["abs_d"].to_numpy(dtype="float64", copy=True)
    d_med = out["d_med"].to_numpy(dtype="float64", copy=True)
    hour = out["hour"].to_numpy(dtype="float64", copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    hora_fin = HORA_INICIO_FIXING + ventana_h  # puede superar 24 -> ventana envuelve medianoche

    state = 0  # 0 = plano, 1 = largo spread, 2 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        di = abs_d[i]
        dmedi = d_med[i]
        hi = hour[i]

        if np.isnan(zi) or np.isnan(di) or np.isnan(dmedi) or np.isnan(hi):
            continue

        if hora_fin <= 24:
            in_window = (hi >= HORA_INICIO_FIXING) and (hi < hora_fin)
        else:
            in_window = (hi >= HORA_INICIO_FIXING) or (hi < (hora_fin - 24))

        jump_ok = di > dmedi

        if state == 0:
            if in_window and jump_ok and zi <= -z_entry:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif in_window and jump_ok and zi >= z_entry:
                entries_short[i] = True
                state = 2
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if (abs(zi) <= z_exit) or (bars_in_pos >= hold_max):
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
        elif state == 2:
            bars_in_pos += 1
            if (abs(zi) <= z_exit) or (bars_in_pos >= hold_max):
                exits_short[i] = True
                state = 0
                bars_in_pos = 0

    idx = out.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto