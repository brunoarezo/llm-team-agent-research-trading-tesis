import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (2, 5, "int"),
    "umbral_std": (0.5, 2.5, "float"),
    "ventana_std": (200, 800, "int"),
    "barras_salida": (2, 8, "int"),
}


def _london_close_window_mask(df):
    # Barra que cubre 15:30-16:00 hora de Londres: la etiqueta de la barra
    # de 30min se asume al inicio del intervalo, por lo que buscamos hour==15, minute==30.
    idx = df.index
    return (idx.hour == 15) & (idx.minute == 30)


def _pre_window_close_mask(df):
    # Barra que cubre 15:00-15:30 (el cierre previo a la ventana del fixing)
    idx = df.index
    return (idx.hour == 15) & (idx.minute == 0)


def _exit_window_mask(df):
    # Barra que cubre 17:30-18:00 hora de Londres
    idx = df.index
    return (idx.hour == 17) & (idx.minute == 30)


def indicators(df, k_barras, umbral_std, ventana_std, barras_salida):
    close = df["close"]

    ret_1 = close.pct_change()
    ret_k = close.pct_change(periods=k_barras)

    # Volatilidad histórica del retorno de k barras, calculada solo con
    # información pasada (rolling, sin center, min_periods para evitar NaN largo)
    std_ret_k = ret_k.rolling(window=ventana_std, min_periods=ventana_std).std()

    z_ret_k = ret_k / std_ret_k

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret_1
    out["ret_k"] = ret_k
    out["std_ret_k"] = std_ret_k
    out["z_ret_k"] = z_ret_k
    out["is_fixing_bar"] = _london_close_window_mask(df)
    out["is_pre_window_bar"] = _pre_window_close_mask(df)
    out["is_exit_time_bar"] = _exit_window_mask(df)

    return out


def generate_signals(df, k_barras, umbral_std, ventana_std, barras_salida):
    ind = indicators(df, k_barras, umbral_std, ventana_std, barras_salida)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    fixing_mask = ind["is_fixing_bar"].to_numpy()
    pre_window_mask = ind["is_pre_window_bar"].to_numpy()
    z_ret_k = ind["z_ret_k"].to_numpy()
    close_vals = close.to_numpy()

    entry_flags = np.zeros(n, dtype=bool)
    exit_flags = np.zeros(n, dtype=bool)

    # Nivel de referencia: cierre de la barra previa a la ventana del fixing
    # (15:00-15:30), consultado solo desde barras posteriores.
    ref_level = np.full(n, np.nan)
    last_pre_close = np.nan
    for i in range(n):
        if pre_window_mask[i]:
            last_pre_close = close_vals[i]
        ref_level[i] = last_pre_close

    in_position = False
    entry_idx = -1
    entry_ref_level = np.nan

    for i in range(n):
        if not in_position:
            if fixing_mask[i]:
                z = z_ret_k[i]
                if not np.isnan(z) and z < -umbral_std:
                    entry_flags[i] = True
                    in_position = True
                    entry_idx = i
                    entry_ref_level = ref_level[i]
        else:
            bars_since_entry = i - entry_idx
            # Salida anticipada: el precio recupera el nivel previo al fixing
            recovered = (not np.isnan(entry_ref_level)) and (close_vals[i] >= entry_ref_level)
            timed_out = bars_since_entry >= barras_salida
            if recovered or timed_out:
                exit_flags[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_level = np.nan

    entries[:] = entry_flags
    exits[:] = exit_flags

    return entries, exits