import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/desviación del spread
    "z_in": (1.0, 3.0, "float"),      # umbral de z-score para entrar
    "z_out": (0.1, 1.5, "float"),     # umbral de z-score para salir por reversión
    "disp_mult": (0.5, 2.5, "float"), # dispersión mínima exigida, relativa a su propia mediana de largo plazo
    "hold_max": (5, 60, "int"),       # barras máximas en posición antes de forzar salida
}


def _build_spread(df_a, df_b, ventana):
    """Alinea las dos patas y calcula spread, media, desviación y su referencia
    de largo plazo. Todo causal (rolling hacia atrás, sin shift negativo)."""
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - spread_mean) / spread_std

    # Referencia de dispersión de largo plazo: mediana de la propia desviación
    # sobre una ventana más amplia (múltiplo fijo de `ventana`, no es un
    # parámetro libre adicional). Sirve para exigir que el spread esté
    # "suficientemente vivo" antes de operar, en términos relativos y no con
    # un umbral absoluto atado a la escala del par.
    long_window = ventana * 3
    std_ref = spread_std.rolling(long_window, min_periods=ventana).median()

    return idx, spread, spread_mean, spread_std, z, std_ref


def indicators(df_a, df_b, ventana, z_in, z_out, disp_mult, hold_max):
    idx, spread, spread_mean, spread_std, z, std_ref = _build_spread(df_a, df_b, ventana)

    disp_threshold = disp_mult * std_ref

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_ref"] = std_ref
    out["disp_threshold"] = disp_threshold
    out["z_in_upper"] = z_in
    out["z_in_lower"] = -z_in
    out["z_out_upper"] = z_out
    out["z_out_lower"] = -z_out
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, disp_mult, hold_max):
    idx, spread, spread_mean, spread_std, z, std_ref = _build_spread(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    std_vals = spread_std.to_numpy()
    ref_vals = std_ref.to_numpy()

    disp_min_vals = disp_mult * ref_vals

    position = 0          # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        si = std_vals[i]
        ri = disp_min_vals[i]

        if math.isnan(zi) or math.isnan(si) or math.isnan(ri):
            continue

        if position == 0:
            disp_ok = si > ri
            if disp_ok and zi < -z_in:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif disp_ok and zi > z_in:
                entradas_corto[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            bars_held = i - entry_bar
            if abs(zi) < z_out or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if abs(zi) < z_out or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto