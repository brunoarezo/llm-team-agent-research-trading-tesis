import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1, 6, "int"),
    "n": (10, 80, "int"),
    "z": (1.0, 4.0, "float"),
    "m": (1.0, 3.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def _session_mask(index):
    # Tramo de mínima actividad declarado: madrugada europea / tramo asiático,
    # aprox 00:00-07:00 UTC.
    hours = index.hour
    return (hours >= 0) & (hours < 7)


def indicators(df, k, n, z, m, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()
    # retorno acumulado de las ultimas k barras cerradas (incluye la barra actual
    # como ultima barra cerrada en el momento de evaluacion)
    ret_k = close.pct_change(periods=k)

    # desviacion tipica de retornos de k barras, calculada sobre ventana de n
    # barras previas YA CERRADAS -> se desplaza 1 para no usar la barra actual
    # en su propio umbral
    std_k = ret_k.rolling(window=n, min_periods=n).std()
    std_k_prev = std_k.shift(1)

    vol_ma = volume.rolling(window=n, min_periods=n).mean()
    vol_ma_prev = vol_ma.shift(1)
    vol_ratio = volume / vol_ma_prev

    in_session = pd.Series(_session_mask(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["std_k_prev"] = std_k_prev
    out["vol_ratio"] = vol_ratio
    out["in_session"] = in_session.astype(float)
    out["crash_threshold"] = -z * std_k_prev
    return out


def generate_signals(df, k, n, z, m, hold_bars):
    ind = indicators(df, k, n, z, m, hold_bars)
    close = df["close"]

    crash_cond = ind["ret_k"] < ind["crash_threshold"]
    volume_cond = ind["vol_ratio"] > m
    session_cond = ind["in_session"] > 0.5

    valid = ind["std_k_prev"].notna() & ind["vol_ratio"].notna()

    entries = crash_cond & volume_cond & session_cond & valid
    entries = entries.fillna(False)

    n_bars = len(df)
    entry_idx = np.where(entries.to_numpy())[0]

    exits = pd.Series(False, index=df.index)
    close_vals = close.to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            # ya cubierto por una posicion previa aun abierta; evitar
            # solapamientos no es obligatorio pero mantenemos logica simple
            pass
        entry_price = close_vals[i]
        captured_drop = -ind["ret_k"].iloc[i]  # magnitud positiva de la caida
        target_price = entry_price * (1.0 + captured_drop / 2.0)

        exit_i = None
        max_j = min(i + hold_bars, n_bars - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] >= target_price:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        if exit_i > i:
            exits.iloc[exit_i] = True

    return entries, exits