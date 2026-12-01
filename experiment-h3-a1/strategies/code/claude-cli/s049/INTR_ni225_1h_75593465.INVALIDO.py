import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),
    "n_ret": (3, 15, "int"),
    "umbral_ret": (0.5, 5.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_apertura, n_ret, umbral_ret, hold_bars):
    close = df["close"]
    high = df["high"]

    # Retorno acumulado de las n_ret barras YA CERRADAS antes de la barra actual
    # (cierre de la semana previa + hueco de apertura del lunes ya materializado).
    close_prev = close.shift(1)
    ret_n = close_prev.pct_change(n_ret)

    # Máximo (resistencia) de las n_ret barras cerradas antes de la barra actual.
    level_max = high.shift(1).rolling(window=n_ret, min_periods=n_ret).max()

    # Marca la PRIMERA barra de cada lunes cuya hora sea >= hora_apertura.
    idx = df.index
    is_monday = idx.dayofweek == 0
    is_open_hour = idx.hour >= hora_apertura
    candidate = pd.Series(is_monday & is_open_hour, index=idx)

    day = idx.normalize()
    rank_in_day = candidate.groupby(day).cumsum()
    first_bar_flag = (candidate & (rank_in_day == 1)).astype(float)

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "level_max": level_max,
            "first_bar_flag": first_bar_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, n_ret, umbral_ret, hold_bars):
    ind = indicators(df, hora_apertura, n_ret, umbral_ret, hold_bars)

    ret_n = ind["ret_n"]
    level_max = ind["level_max"]
    first_bar = ind["first_bar_flag"].astype(bool)

    umbral = umbral_ret / 100.0

    # Señal cruda: primera barra del lunes (hora >= hora_apertura) con caída
    # acumulada previa mayor que el umbral. Se exige que ret_n y level_max
    # existan (suficiente historia) para que la condición esté bien definida.
    raw_signal = first_bar & ret_n.notna() & level_max.notna() & (ret_n < -umbral)

    n = len(df)
    close_vals = df["close"].to_numpy()
    level_max_vals = level_max.to_numpy()
    raw_signal_vals = raw_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_level_max = np.nan
    pending_signal_idx = None  # índice de la barra donde se generó la señal

    for i in range(n):
        # 1) Gestionar salida de una posición abierta (usando el cierre de esta barra)
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_level_max or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                entry_level_max = np.nan
                bars_in_trade = 0

        # 2) Ejecutar entrada pendiente en la apertura de esta barra
        #    (la señal se generó en la barra anterior, i-1)
        if pending_signal_idx is not None and pending_signal_idx == i - 1:
            if not in_position:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_level_max = level_max_vals[pending_signal_idx]
            pending_signal_idx = None

        # 3) Registrar una nueva señal generada en esta barra (barra cerrada),
        #    a ejecutar en la apertura de la siguiente, solo si no hay ya una
        #    señal pendiente ni una posición abierta.
        if raw_signal_vals[i] and not in_position and pending_signal_idx is None:
            pending_signal_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits