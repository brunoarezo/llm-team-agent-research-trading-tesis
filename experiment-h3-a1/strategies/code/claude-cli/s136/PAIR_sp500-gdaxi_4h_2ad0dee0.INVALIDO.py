import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_disp": (0.005, 0.05, "float"),
    "hold_max": (5, 100, "int"),
}


def _log_ratio_stats(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv
    return log_ratio, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_disp, hold_max):
    log_ratio, media, desv, z = _log_ratio_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_disp"] = min_disp
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_disp, hold_max):
    log_ratio, media, desv, z = _log_ratio_stats(df_a, df_b, ventana)

    valid = z.notna() & desv.notna()
    disp_ok = desv >= min_disp

    entradas_largo = valid & disp_ok & (z <= -entry_z)
    entradas_corto = valid & disp_ok & (z >= entry_z)

    # Aseguramos exclusividad explícita (no pueden coincidir por construcción,
    # pero se fuerza por robustez ante NaN/bordes).
    entradas_corto = entradas_corto & ~entradas_largo

    # --- Simulación secuencial de estado para calcular salidas ---
    n = len(df_a)
    z_vals = z.values
    exit_thr = exit_z

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = (zi_valid and abs(zi) <= exit_thr) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (zi_valid and abs(zi) <= exit_thr) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        # No se puede entrar y salir en la misma barra sobre la misma posición,
        # y no se entra si ya hay una posición abierta (evita solapes).
        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto