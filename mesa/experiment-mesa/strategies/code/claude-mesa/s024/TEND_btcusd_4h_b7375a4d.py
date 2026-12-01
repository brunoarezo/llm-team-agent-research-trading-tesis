import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_frac": (0.62, 0.85, "float"),
    "close_loc": (0.5, 0.74, "float"),
    "hold_bars": (8, 18, "int"),
}


def indicators(df, v_frac, close_loc, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(100, min_periods=100).mean()

    broker_hour = df.index.hour

    hour_ok = pd.Series(
        np.isin(broker_hour, [12, 16]), index=df.index
    )

    range_bar = high - low
    close_loc_val = pd.Series(np.nan, index=df.index)
    valid_range = range_bar > 0
    close_loc_val[valid_range] = (close[valid_range] - low[valid_range]) / range_bar[valid_range]

    # mediana del volumen de las ultimas 60 barras ANTERIORES con la misma hora
    vol_med_same_hour = pd.Series(np.nan, index=df.index)
    hour_arr = broker_hour
    vol_arr = volume.values
    n = len(df)
    # Para cada hora de broker, calculamos la mediana movil de 60 sobre las barras de esa hora,
    # usando solo valores estrictamente anteriores a t.
    for h in np.unique(hour_arr):
        mask = hour_arr == h
        idx_h = np.where(mask)[0]
        vol_h = pd.Series(vol_arr[idx_h])
        # mediana de las 60 barras anteriores (shift(1) para excluir la propia barra)
        med_h = vol_h.shift(1).rolling(60, min_periods=60).median()
        vol_med_same_hour.iloc[idx_h] = med_h.values

    vol_threshold = v_frac * vol_med_same_hour

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour_ok"] = hour_ok
    out["range_bar"] = range_bar
    out["close_loc_val"] = close_loc_val
    out["vol_med_same_hour"] = vol_med_same_hour
    out["vol_threshold"] = vol_threshold
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, v_frac, close_loc, hold_bars):
    ind = indicators(df, v_frac, close_loc, hold_bars)

    close = df["close"]
    broker_hour = df.index.hour

    cond_range = ind["range_bar"] > 0
    cond_above_sma = close > ind["sma"]
    cond_dry = df["volume"] < ind["vol_threshold"]
    cond_close_top = ind["close_loc_val"] >= close_loc
    cond_hour = ind["hour_ok"]

    raw_entry = (
        cond_range
        & cond_above_sma
        & cond_dry
        & cond_close_top
        & cond_hour
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_vals = ind["sma"].values
    close_vals = close.values
    hour_vals = broker_hour
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            # evaluar salida solo desde la barra siguiente a la entrada
            if i > entry_idx:
                bars_held = i - entry_idx
                # salida por ruptura de estructura: close cae por debajo de la SMA
                break_exit = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
                # salida por tope de tenencia
                time_exit = bars_held >= hold_bars

                do_exit = break_exit or time_exit

                if do_exit:
                    # regla de medianoche: si esta barra es hora 0, trasladar a la siguiente
                    if hour_vals[i] == 0 and i + 1 < n:
                        # no se ejecuta aqui; se marcara en la siguiente iteracion
                        # forzamos la salida en la barra i+1 guardando un flag mediante
                        # el truco de extender el conteo: se maneja abajo
                        pending_midnight_exit = True
                    else:
                        exits.iloc[i] = True
                        in_position = False
                        entry_idx = -1
                        continue
                else:
                    pending_midnight_exit = False
            else:
                pending_midnight_exit = False

            if in_position and i > entry_idx:
                # manejar el caso de salida pospuesta por medianoche en la barra anterior
                if hour_vals[i] == 0:
                    pass  # ya evaluado arriba

    # Reimplementacion limpia del bucle para manejar correctamente el traslado de medianoche
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    force_exit_next = False

    for i in range(n):
        if in_position:
            if force_exit_next:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                force_exit_next = False
                continue

            if i > entry_idx:
                bars_held = i - entry_idx
                break_exit = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
                time_exit = bars_held >= hold_bars
                do_exit = break_exit or time_exit

                if do_exit:
                    if hour_vals[i] == 0:
                        force_exit_next = True
                    else:
                        exits.iloc[i] = True
                        in_position = False
                        entry_idx = -1

        if not in_position and not force_exit_next:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits