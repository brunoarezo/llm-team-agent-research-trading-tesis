import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_disp": (16, 28, "int"),
    "u_colapso": (0.46, 0.55, "float"),
    "margen_record": (1.03, 1.08, "float"),
    "mult_salida": (1.6, 2.6, "float"),
    "tope_tenencia": (16, 32, "int"),
}


def indicators(df, w_disp, u_colapso, margen_record, mult_salida, tope_tenencia):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    d = (high - low) / close
    d6 = d.rolling(window=6, min_periods=6).mean()
    dw = d.rolling(window=w_disp, min_periods=w_disp).mean()
    q = d6 / (d6 + dw)

    # record de q contra las w_disp barras anteriores (sin incluir la actual)
    q_prev_max = q.shift(1).rolling(window=w_disp, min_periods=w_disp).max()
    is_record = q >= (margen_record * q_prev_max)

    s30 = d.rolling(window=30, min_periods=30).mean()

    out = pd.DataFrame(index=df.index)
    out["d"] = d
    out["d6"] = d6
    out["dw"] = dw
    out["q"] = q
    out["q_prev_max"] = q_prev_max
    out["is_record"] = is_record.astype(float)
    out["s30"] = s30
    return out


def generate_signals(df, w_disp, u_colapso, margen_record, mult_salida, tope_tenencia):
    ind = indicators(df, w_disp, u_colapso, margen_record, mult_salida, tope_tenencia)
    q = ind["q"]
    is_record = ind["is_record"].fillna(False).astype(bool)
    s30 = ind["s30"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    idx = df.index
    q_vals = q.values
    is_record_vals = is_record.values
    s30_vals = s30.values
    high_vals = df["high"].values
    low_vals = df["low"].values
    close_vals = df["close"].values
    open_vals = df["open"].values
    is_midnight_vals = is_midnight

    record_active_until = -1  # índice barra hasta la cual el record sigue vivo (inclusive)
    position_open = False
    entry_idx = -1
    entry_open = np.nan
    entry_s30 = np.nan
    pending_signal = False  # senal detectada, esperando apertura operable
    pending_cancel_check = False

    min_lookback = max(6, w_disp, 30) + 1

    for t in range(min_lookback, n):
        # Gestion de posicion abierta: evaluar salida en la barra t (usando datos de la barra t,
        # que ya esta cerrada al momento de decidir en t, pero la ejecucion es en t o apertura siguiente)
        if position_open:
            bars_held = t - entry_idx
            target = entry_open * (1 + mult_salida * entry_s30)
            floor_ = entry_open * (1 - mult_salida * entry_s30)

            hit_target = high_vals[t] >= target
            hit_floor = low_vals[t] <= floor_
            hit_time = bars_held >= tope_tenencia

            if hit_target or hit_floor or hit_time:
                if is_midnight_vals[t]:
                    # no ejecutar en barra de medianoche; buscar siguiente apertura operable
                    exec_idx = t + 1
                    while exec_idx < n and is_midnight_vals[exec_idx]:
                        exec_idx += 1
                    if exec_idx < n:
                        exits.iloc[exec_idx] = True
                        position_open = False
                else:
                    exec_idx = t + 1
                    while exec_idx < n and is_midnight_vals[exec_idx]:
                        exec_idx += 1
                    if exec_idx < n:
                        exits.iloc[exec_idx] = True
                        position_open = False

        # Deteccion de record (paso 1): usa barra t cerrada, incluso si es medianoche (regla a)
        if is_record_vals[t]:
            record_active_until = t + 10  # caduca a las 10 barras cerradas

        # Deteccion de perforacion (paso 2): dentro de la ventana activa del record
        if (not position_open) and (t <= record_active_until) and t > 0:
            q_curr = q_vals[t]
            q_prev = q_vals[t - 1]
            if (not np.isnan(q_curr)) and (not np.isnan(q_prev)):
                if q_prev >= u_colapso and q_curr < u_colapso:
                    # evento t* = t, se compra en apertura de la siguiente barra operable
                    exec_idx = t + 1
                    while exec_idx < n and is_midnight_vals[exec_idx]:
                        exec_idx += 1
                    if exec_idx < n:
                        s30_fixed = s30_vals[t]
                        event_close = close_vals[t]
                        exec_open = open_vals[exec_idx]
                        if not np.isnan(s30_fixed):
                            floor_check = event_close * (1 - mult_salida * s30_fixed)
                            if exec_open >= floor_check:
                                entries.iloc[exec_idx] = True
                                position_open = True
                                entry_idx = exec_idx
                                entry_open = exec_open
                                entry_s30 = s30_fixed
                            # si esta por debajo del suelo, senal cancelada (no se abre)
                        record_active_until = -1  # el record se descarta tras evaluarse

    return entries, exits