import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N_sigma": (20, 60, "int"),
    "N_range": (10, 30, "int"),
    "q": (0.5, 2.5, "float"),
    "k": (0.75, 2.25, "float"),
    "H": (1, 7, "int"),
}


def indicators(df, N_sigma, N_range, q, k, H):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index

    # Barra de evento: la que abre a las 12:30 UTC
    is_event = pd.Series((idx.hour == 12) & (idx.minute == 30), index=idx)

    r = (close - open_) / open_
    rango = (high - low) / open_

    event_idx = idx[is_event.values]
    r_event = r.loc[event_idx]
    rango_event = rango.loc[event_idx]

    # sigma y mediana del rango: solo con días de evento previos ya cerrados
    # (shift(1) sobre la serie de eventos excluye el propio evento actual)
    sigma_event = r_event.rolling(window=N_sigma, min_periods=N_sigma).std().shift(1)
    median_rango_event = (
        rango_event.rolling(window=N_range, min_periods=N_range).median().shift(1)
    )

    sigma = pd.Series(np.nan, index=idx)
    median_rango = pd.Series(np.nan, index=idx)
    sigma.loc[sigma_event.index] = sigma_event.values
    median_rango.loc[median_rango_event.index] = median_rango_event.values

    threshold_return = -q * sigma          # nivel negativo: r por debajo dispara
    threshold_rango = k * median_rango     # nivel de rango minimo para confirmar

    # Nivel de recuperacion del 50% del recorrido adverso de la barra de evento
    recovery_level = open_ - 0.5 * r.abs() * open_

    out = pd.DataFrame(index=idx)
    out["is_event"] = is_event.astype(float)
    out["r"] = r
    out["rango"] = rango
    out["sigma"] = sigma
    out["median_rango"] = median_rango
    out["threshold_return"] = threshold_return
    out["threshold_rango"] = threshold_rango
    out["recovery_level"] = recovery_level
    out["event_low"] = low.where(is_event)
    return out


def generate_signals(df, N_sigma, N_range, q, k, H):
    ind = indicators(df, N_sigma, N_range, q, k, H)
    n = len(df)
    idx = df.index

    is_event = ind["is_event"].to_numpy(dtype=bool)
    r_vals = ind["r"].to_numpy()
    rango_vals = ind["rango"].to_numpy()
    threshold_return_vals = ind["threshold_return"].to_numpy()
    threshold_rango_vals = ind["threshold_rango"].to_numpy()
    recovery_level_vals = ind["recovery_level"].to_numpy()

    open_vals = df["open"].to_numpy()
    high_vals = df["high"].to_numpy()
    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_entry_idx = None
    pending_event_low = None
    pending_recovery = None

    active_event_low = None
    active_recovery = None
    active_target_exit = None

    for i in range(n):
        # 1) activar entrada pendiente en la apertura de esta barra
        if pending_entry_idx is not None and pending_entry_idx == i:
            entries[i] = True
            in_position = True
            active_event_low = pending_event_low
            active_recovery = pending_recovery
            active_target_exit = i + H
            pending_entry_idx = None

        # 2) gestionar salida si hay posicion abierta (no en la propia barra de entrada)
        elif in_position:
            invalid = close_vals[i] < active_event_low
            recovered = high_vals[i] >= active_recovery
            time_exit = i >= active_target_exit
            if invalid or recovered or time_exit:
                exits[i] = True
                in_position = False

        # 3) evaluar barra de evento cerrada para preparar una posible entrada futura
        if (not in_position) and (pending_entry_idx is None) and is_event[i]:
            tr = threshold_return_vals[i]
            trg = threshold_rango_vals[i]
            if not np.isnan(tr) and not np.isnan(trg):
                fuerte_venta = r_vals[i] < tr
                reaccion_real = rango_vals[i] > trg
                if fuerte_venta and reaccion_real and (i + 1 < n):
                    pending_entry_idx = i + 1
                    pending_event_low = low_vals[i]
                    pending_recovery = recovery_level_vals[i]

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s