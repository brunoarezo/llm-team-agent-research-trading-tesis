import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_record": (20, 60, "int"),
    "k_absorcion": (6, 24, "int"),
    "s30_window": (20, 40, "int"),
    "target_mult": (1.5, 3.2, "float"),
    "max_hold": (15, 40, "int"),
}


def indicators(df, w_record, k_absorcion, s30_window, target_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_hl = (high - low)
    close_minus_low = (close - low)

    sum_range = range_hl.rolling(window=k_absorcion, min_periods=k_absorcion).sum()
    sum_close_low = close_minus_low.rolling(window=k_absorcion, min_periods=k_absorcion).sum()

    a = sum_close_low / sum_range.replace(0.0, np.nan)
    a = a.clip(lower=0.0, upper=1.0)

    # record previo: maximo de las w_record barras anteriores a la actual (excluyendo la actual)
    a_prev_max = a.shift(1).rolling(window=w_record, min_periods=w_record).max()

    s30 = (range_hl / close).rolling(window=s30_window, min_periods=s30_window).mean()

    out = pd.DataFrame(index=df.index)
    out["a"] = a
    out["a_prev_max"] = a_prev_max
    out["s30"] = s30
    out["sum_range"] = sum_range
    return out


def generate_signals(df, w_record, k_absorcion, s30_window, target_mult, max_hold):
    ind = indicators(df, w_record, k_absorcion, s30_window, target_mult, max_hold)
    a = ind["a"]
    a_prev_max = ind["a_prev_max"]
    s30 = ind["s30"]
    sum_range = ind["sum_range"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    idx = df.index

    is_midnight = (idx.hour == 0) if hasattr(idx, "hour") else pd.Series(False, index=df.index).values

    margin = 0.02

    in_position = False
    entry_idx = None
    entry_open = None
    entry_s30 = None
    pending_signal = False  # senal viva esperando apertura operable (regla medianoche b)
    pending_event_close = None

    a_arr = a.values
    a_prev_max_arr = a_prev_max.values
    s30_arr = s30.values
    sum_range_arr = sum_range.values

    for t in range(n):
        # --- gestionar posicion abierta: evaluar salidas sobre barras posteriores a la entrada ---
        if in_position:
            bars_since_entry = t - entry_idx
            target_price = entry_open * (1 + target_mult * entry_s30)
            floor_price = entry_open * (1 - target_mult * entry_s30)

            hit_target = high[t] >= target_price
            hit_floor = low[t] <= floor_price
            time_up = bars_since_entry >= max_hold

            if (hit_target or hit_floor or time_up) and not is_midnight[t]:
                exits.iloc[t] = True
                in_position = False
                entry_idx = None
                entry_open = None
                entry_s30 = None
            elif (hit_target or hit_floor or time_up) and is_midnight[t]:
                # queda viva, se resuelve en la primera apertura operable posterior
                pass
            else:
                # revisar si una salida quedo pendiente de una barra de medianoche anterior
                pass

        # chequeo de salida pendiente de barra de medianoche anterior (ejecutar ahora si ya no es medianoche)
        if in_position and not is_midnight[t] and t > 0:
            bars_since_entry = t - entry_idx
            target_price = entry_open * (1 + target_mult * entry_s30)
            floor_price = entry_open * (1 - target_mult * entry_s30)
            was_midnight_prev = is_midnight[t - 1]
            if was_midnight_prev:
                prev_bars = (t - 1) - entry_idx
                prev_hit_target = high[t - 1] >= target_price
                prev_hit_floor = low[t - 1] <= floor_price
                prev_time_up = prev_bars >= max_hold
                if prev_hit_target or prev_hit_floor or prev_time_up:
                    exits.iloc[t] = True
                    in_position = False
                    entry_idx = None
                    entry_open = None
                    entry_s30 = None

        # --- resolver senal pendiente de entrada (regla medianoche b) ---
        if pending_signal and not in_position:
            if not is_midnight[t]:
                # apertura operable disponible
                floor_check = pending_event_close * (1 - target_mult * s30_pending)
                if open_[t] <= floor_check:
                    # suelo perforado antes de abrir -> cancelar
                    pending_signal = False
                else:
                    entries.iloc[t] = True
                    in_position = True
                    entry_idx = t
                    entry_open = open_[t]
                    entry_s30 = s30_pending
                    pending_signal = False
            # si sigue siendo medianoche, se mantiene pendiente (no deberia ocurrir con 4h estandar)

        # --- deteccion de evento record ---
        if not in_position and not pending_signal:
            if not np.isnan(a_arr[t]) and not np.isnan(a_prev_max_arr[t]) and sum_range_arr[t] > 0:
                if a_arr[t] >= margin + a_prev_max_arr[t]:
                    s30_val = s30_arr[t]
                    if not np.isnan(s30_val):
                        if is_midnight[t]:
                            # (a) barra 00:00 calcula pero nunca ejecuta -> senal viva
                            pending_signal = True
                            pending_event_close = close[t]
                            s30_pending = s30_val
                        else:
                            # verificar si la siguiente apertura operable seria la de 00:00
                            next_t = t + 1
                            if next_t < n and is_midnight[next_t]:
                                pending_signal = True
                                pending_event_close = close[t]
                                s30_pending = s30_val
                            elif next_t < n:
                                floor_check = close[t] * (1 - target_mult * s30_val)
                                if open_[next_t] <= floor_check:
                                    pass  # cancelada, suelo perforado
                                else:
                                    entries.iloc[next_t] = True
                                    in_position = True
                                    entry_idx = next_t
                                    entry_open = open_[next_t]
                                    entry_s30 = s30_val

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits