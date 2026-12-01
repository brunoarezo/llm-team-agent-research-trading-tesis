import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_entrada": (0.66, 0.82, "float"),
    "hold_max": (4, 8, "int"),
}

HORAS_SESION = [16, 18, 20, 22]
N_VENTANA = 12
UMBRAL_SALIDA = 0.50


def _session_marks(df):
    mask = df.index.hour.isin(HORAS_SESION)
    cuerpo_alto = np.maximum(df["open"].values, df["close"].values)
    cuerpo_bajo = np.minimum(df["open"].values, df["close"].values)
    high = df["high"].values
    low = df["low"].values

    marca_full = np.where(
        (high == low),
        0,
        np.where((cuerpo_bajo - low) > (high - cuerpo_alto), 1, 0),
    )

    return mask, marca_full


def indicators(df, umbral_entrada, hold_max):
    mask, marca_full = _session_marks(df)

    marca_s = pd.Series(marca_full, index=df.index)
    marca_s = marca_s.where(mask, np.nan)

    marca_sesion_vals = marca_s[mask].values
    n = len(marca_sesion_vals)
    cuota_sesion_vals = np.full(n, np.nan)
    for i in range(N_VENTANA - 1, n):
        cuota_sesion_vals[i] = marca_sesion_vals[i - N_VENTANA + 1: i + 1].sum() / N_VENTANA

    cuota_full = np.full(len(df), np.nan)
    cuota_full[mask] = cuota_sesion_vals

    out = pd.DataFrame(index=df.index)
    out["es_sesion"] = mask
    out["marca"] = marca_s
    out["cuota"] = pd.Series(cuota_full, index=df.index)
    return out


def generate_signals(df, umbral_entrada, hold_max):
    mask, marca_full = _session_marks(df)
    ind = indicators(df, umbral_entrada, hold_max)

    n_total = len(df)
    entries = np.zeros(n_total, dtype=bool)
    exits = np.zeros(n_total, dtype=bool)

    session_idx = np.where(mask)[0]
    cuota_sesion = ind["cuota"].values[session_idx]
    n_s = len(session_idx)

    in_position = False
    entry_pos_s = -1

    for pos_s in range(n_s):
        global_idx = session_idx[pos_s]
        cuota_t = cuota_sesion[pos_s]

        if in_position:
            u_minus_e = pos_s - entry_pos_s
            cierre_por_cuota = (u_minus_e >= 2) and (not np.isnan(cuota_t)) and (cuota_t <= UMBRAL_SALIDA)
            cierre_forzado = (pos_s - entry_pos_s) >= hold_max
            if cierre_por_cuota or cierre_forzado:
                exits[global_idx] = True
                in_position = False
                entry_pos_s = -1
            continue

        if pos_s >= N_VENTANA - 1 and not np.isnan(cuota_t) and cuota_t >= umbral_entrada:
            entries[global_idx] = True
            in_position = True
            entry_pos_s = pos_s

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits