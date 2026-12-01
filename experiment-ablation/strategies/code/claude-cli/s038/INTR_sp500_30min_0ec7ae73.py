import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 40, "int"),            # sesiones históricas para estimar sigma y mediana de volumen
    "k": (0.3, 1.5, "float"),        # umbral de entrada en unidades de sigma
    "m": (1.0, 4.0, "float"),        # stop en múltiplos de sigma
    "hold_hours": (12.0, 36.0, "float"),  # horas máximas de calendario en posición
    "vol_mult": (0.5, 2.0, "float"), # multiplicador sobre la mediana de volumen del tramo de cierre
}


def indicators(df, N, k, m, hold_hours, vol_mult):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    # Última barra del tramo de cierre del contado (open 20:30 -> close 21:00 hora servidor)
    mask_bar2 = (hour == 20) & (minute == 30)

    open_prev = df["open"].shift(1)
    r_close_raw = df["close"] / open_prev - 1.0
    r_close = r_close_raw.where(mask_bar2)

    vol_tram_raw = df["volume"] + df["volume"].shift(1)
    vol_tram = vol_tram_raw.where(mask_bar2)

    # Series solo con las observaciones del tramo de cierre, en orden cronológico
    r_slot = r_close.dropna()
    sigma_slot = r_slot.shift(1).rolling(window=N, min_periods=N).std()

    vol_slot = vol_tram.dropna()
    median_slot = vol_slot.shift(1).rolling(window=N, min_periods=N).median()

    sigma = pd.Series(np.nan, index=idx)
    sigma.loc[sigma_slot.index] = sigma_slot.values

    median_vol = pd.Series(np.nan, index=idx)
    median_vol.loc[median_slot.index] = median_slot.values

    z = r_close / sigma
    vol_ratio = vol_tram / median_vol

    out = pd.DataFrame(
        {
            "r_close": r_close,
            "sigma": sigma,
            "z": z,
            "vol_tram": vol_tram,
            "median_vol": median_vol,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df, N, k, m, hold_hours, vol_mult):
    ind = indicators(df, N, k, m, hold_hours, vol_mult)
    idx = df.index
    n = len(idx)

    cond_bar2 = (
        (ind["z"] < -k)
        & (ind["vol_ratio"] >= vol_mult)
        & ind["z"].notna()
        & ind["vol_ratio"].notna()
    )

    # La señal calculada en la última barra del tramo de cierre dispara la entrada
    # en la apertura de la primera barra posterior (sin usar información futura).
    entries_raw = cond_bar2.shift(1).fillna(False).astype(bool)

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    hour_arr = idx.hour.to_numpy()
    minute_arr = idx.minute.to_numpy()
    entries_raw_arr = entries_raw.to_numpy()
    sigma_arr = ind["sigma"].to_numpy()

    max_hold = pd.Timedelta(hours=float(hold_hours))

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_time = None
    sigma_entry = np.nan

    for i in range(n):
        t = idx[i]
        if not in_position:
            if entries_raw_arr[i]:
                entries_out[i] = True
                in_position = True
                entry_price = open_arr[i]
                entry_time = t
                # sigma estimada en la barra del tramo de cierre que originó la señal (i-1)
                sigma_entry = sigma_arr[i - 1] if i > 0 else np.nan
        else:
            current_close = close_arr[i]
            ret_since_entry = current_close / entry_price - 1.0
            elapsed = t - entry_time

            # Barra cuya apertura coincide con la apertura del contado del día siguiente
            scheduled_exit = (hour_arr[i] == 15) and (minute_arr[i] == 30)

            stop_hit = (
                (not np.isnan(sigma_entry))
                and (sigma_entry > 0)
                and (ret_since_entry <= -m * sigma_entry)
            )

            time_forced = elapsed >= max_hold

            if scheduled_exit or stop_hit or time_forced:
                exits_out[i] = True
                in_position = False
                entry_price = np.nan
                entry_time = None
                sigma_entry = np.nan

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)
    return entries, exits