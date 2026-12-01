import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),     # nº de sesiones pasadas para estimar la volatilidad de la barra de apertura
    "k_umbral": (0.5, 3.0, "float"),   # múltiplo de esa volatilidad que define un "desplome"
    "h_barras": (4, 20, "int"),        # barras de 30min tras la entrada hasta forzar la salida (cubre la sesión)
}


def _session_open_mask(index):
    """
    Detecta la barra que abre la sesión americana según el horario del índice.
    Prueba primero horarios estándar (UTC / CET / hora local ya convertida a US),
    y si ninguno aparece en los datos, usa la primera barra de cada día natural
    como aproximación (caso de datos ya recortados a horario de sesión).
    Depende únicamente de las marcas de tiempo, nunca de barras futuras.
    """
    hours = index.hour
    minutes = index.minute
    candidatos = [(13, 30), (14, 30), (9, 30), (9, 0)]
    for hh, mm in candidatos:
        mask = (hours == hh) & (minutes == mm)
        if mask.any():
            return mask
    dates = index.normalize().values
    mask = np.empty(len(dates), dtype=bool)
    mask[0] = True
    mask[1:] = dates[1:] != dates[:-1]
    return mask


def indicators(df, n_sesiones, k_umbral, h_barras):
    open_ = df["open"]
    close_ = df["close"]
    high_ = df["high"]

    mask_open_arr = _session_open_mask(df.index)
    mask_open = pd.Series(mask_open_arr, index=df.index)

    # retorno de la barra de apertura de la sesión (open->close de esa misma barra ya cerrada)
    ret = (close_ - open_) / open_

    # volatilidad histórica de ESA barra concreta, usando solo sesiones pasadas
    idx_open = df.index[mask_open_arr]
    ret_open_seq = ret.loc[idx_open]
    std_open_seq = ret_open_seq.rolling(window=n_sesiones, min_periods=n_sesiones).std().shift(1)

    std_prev = pd.Series(np.nan, index=df.index)
    std_prev.loc[idx_open] = std_open_seq.values

    umbral = -k_umbral * std_prev

    crash = mask_open & (ret < umbral)

    # precio de apertura de la barra de desplome, propagado hacia adelante
    # como máximo h_barras filas (ventana de la operación), sin usar futuro
    crash_open_price = pd.Series(np.nan, index=df.index)
    crash_open_price[crash] = open_[crash]
    active_crash_open = crash_open_price.ffill(limit=int(h_barras))

    recovery_gap = high_ - active_crash_open

    out = pd.DataFrame(
        {
            "ret_apertura": ret,
            "std_prev_sesiones": std_prev,
            "umbral": umbral,
            "mask_apertura": mask_open.astype(float),
            "crash": crash.astype(float),
            "crash_open_activo": active_crash_open,
            "recovery_gap": recovery_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sesiones, k_umbral, h_barras):
    ind = indicators(df, n_sesiones, k_umbral, h_barras)

    crash = ind["crash"].fillna(0).astype(bool).values
    open_vals = df["open"].values
    high_vals = df["high"].values
    n_bars = len(df)
    h = int(h_barras)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    crash_positions = np.flatnonzero(crash)
    for pos in crash_positions:
        entries[pos] = True
        crash_open = open_vals[pos]
        last_pos = min(pos + h, n_bars - 1)
        exit_pos = last_pos
        for j in range(pos + 1, last_pos + 1):
            if high_vals[j] >= crash_open:
                exit_pos = j
                break
        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits