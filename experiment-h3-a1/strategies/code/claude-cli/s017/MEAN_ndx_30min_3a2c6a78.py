import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "k_umbral": (0.3, 2.0, "float"),
    "h_barras": (3, 8, "int"),
}


def indicators(df, n_sesiones, k_umbral, h_barras):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    first_bar = (hour == 10) & (minute == 0)
    last_bar = (hour == 16) & (minute == 0)

    ret_apertura = (df["close"] - df["open"]) / df["open"]

    first_bar_series = pd.Series(first_bar, index=df.index)
    ret_open_only = ret_apertura.where(first_bar_series)
    ret_open_sessions = ret_open_only.dropna()

    sigma_sessions = (
        ret_open_sessions.rolling(window=n_sesiones, min_periods=n_sesiones)
        .std()
        .shift(1)
    )

    sigma_full = pd.Series(np.nan, index=df.index)
    sigma_full.loc[sigma_sessions.index] = sigma_sessions.values

    umbral_entrada = -k_umbral * sigma_full

    out = pd.DataFrame(index=df.index)
    out["ret_apertura"] = ret_apertura.where(first_bar_series)
    out["sigma_referencia"] = sigma_full
    out["umbral_entrada"] = umbral_entrada
    out["es_primera_barra"] = first_bar.astype(float)
    out["es_ultima_barra"] = last_bar.astype(float)
    return out


def generate_signals(df, n_sesiones, k_umbral, h_barras):
    ind = indicators(df, n_sesiones, k_umbral, h_barras)
    n = len(df)

    first_bar = ind["es_primera_barra"].to_numpy() == 1.0
    last_bar = ind["es_ultima_barra"].to_numpy() == 1.0
    ret_apertura = ind["ret_apertura"].to_numpy()
    sigma_full = ind["sigma_referencia"].to_numpy()

    valid = first_bar & ~np.isnan(sigma_full) & ~np.isnan(ret_apertura)
    entries_arr = np.zeros(n, dtype=bool)
    entries_arr[valid] = ret_apertura[valid] < (-k_umbral * sigma_full[valid])

    exits_arr = np.zeros(n, dtype=bool)
    last_bar_positions = np.flatnonzero(last_bar)
    entry_positions = np.flatnonzero(entries_arr)

    for pos in entry_positions:
        search_pos = np.searchsorted(last_bar_positions, pos, side="left")
        if search_pos < len(last_bar_positions):
            session_end_pos = last_bar_positions[search_pos]
        else:
            session_end_pos = n - 1

        exit_target = pos + h_barras
        if exit_target > session_end_pos:
            exit_target = session_end_pos
        if exit_target >= n:
            exit_target = n - 1
        if exit_target < 0:
            exit_target = 0

        exits_arr[exit_target] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits