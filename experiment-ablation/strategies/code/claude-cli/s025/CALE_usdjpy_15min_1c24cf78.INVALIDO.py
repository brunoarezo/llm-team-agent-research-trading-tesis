import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (0.5, 3.0, "float"),          # umbral de desviaciones típicas para disparar la señal
    "M": (10, 60, "int"),              # nº de días previos usados para estimar la volatilidad de la ventana
    "H": (2, 12, "int"),               # barras de 15min que se mantiene la posición como máximo
    "window_bars": (3, 10, "int"),     # nº de barras de 15min que componen la ventana previa a la fijación
}


def _entry_time_mask(df):
    # Barra que abre justo después de la fijación de Tokio (~09:55 JST = 00:55 UTC).
    # Se asume índice en UTC: la barra de entrada es la que abre a las 01:00 UTC.
    hour = df.index.hour
    minute = df.index.minute
    mask = (hour == 1) & (minute == 0)
    return pd.Series(mask, index=df.index)


def indicators(df, K, M, H, window_bars):
    window_bars = int(window_bars)
    M = int(M)

    open_ = df["open"]
    close = df["close"]

    # Nivel de precio previo al inicio de la ventana (usado también como objetivo de recuperación)
    window_start_open = open_.shift(window_bars)
    # Cierre justo antes de la fijación (última barra cerrada de la ventana)
    window_end_close = close.shift(1)

    window_return = (window_end_close - window_start_open) / window_start_open

    entry_mask = _entry_time_mask(df)

    # Volatilidad histórica de ese mismo retorno de ventana, medida solo en días de entrada,
    # usando exclusivamente información de M días anteriores (shift(1) evita usar el dato del propio día)
    wr_entries = window_return[entry_mask]
    vol_entries = wr_entries.rolling(M, min_periods=M).std().shift(1)

    vol = pd.Series(np.nan, index=df.index)
    vol.loc[vol_entries.index] = vol_entries

    threshold = -K * vol

    out = pd.DataFrame(
        {
            "window_return": window_return,
            "vol": vol,
            "threshold": threshold,
            "recovery_level": window_start_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, K, M, H, window_bars):
    window_bars = int(window_bars)
    H = int(H)
    M = int(M)

    ind = indicators(df, K, M, H, window_bars)

    entry_mask = _entry_time_mask(df)

    # Señal cruda: en la barra posterior a la fijación, si el desplazamiento previo
    # fue una caída anormalmente grande (más negativa que -K desviaciones típicas)
    raw_signal = entry_mask & (ind["window_return"] < ind["threshold"])
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    recovery_level = ind["recovery_level"].to_numpy()

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    signal_positions = np.where(raw_signal.to_numpy())[0]

    last_exit_pos = -1
    for entry_pos in signal_positions:
        if entry_pos <= last_exit_pos:
            # ya hay una posición abierta de una señal anterior: no solapar
            continue

        target_level = recovery_level[entry_pos]
        max_exit_pos = min(entry_pos + H, n - 1)

        exit_pos = max_exit_pos  # salida por tiempo por defecto
        if not np.isnan(target_level):
            for j in range(entry_pos + 1, max_exit_pos + 1):
                if close[j] >= target_level:
                    exit_pos = j
                    break

        if exit_pos <= entry_pos:
            exit_pos = min(entry_pos + 1, n - 1)

        entries.iloc[entry_pos] = True
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits