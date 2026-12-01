import numpy as np
import pandas as pd

# Hora de apertura de la sesion de Londres, en la hora del servidor de los datos.
# Es una convencion fija de la sesion (no un parametro libre de optimizacion):
# ancla el punto desde el que se mide el desplazamiento intradia.
LONDON_OPEN_HOUR = 8.0

# Tolerancia (en horas) para casar la hora fraccionaria de una barra de 30min
# con una hora objetivo (apertura de Londres / hora de entrada).
_HOUR_TOL = 0.24

PARAM_SPACE = {
    "hora_entrada": (12.0, 16.0, "float"),  # apertura de la barra objetivo dentro del solapamiento Londres-NY (hora servidor)
    "k_entrada": (1.0, 3.0, "float"),       # umbral de desplazamiento (en desv. tipicas) para disparar la entrada
    "k_salida": (0.5, 2.5, "float"),        # umbral de reversion (en desv. tipicas) para tomar beneficio
    "n_vol": (10, 80, "int"),               # numero de barras de 30min para estimar la desv. tipica de retornos
    "hold_bars": (2, 20, "int"),            # numero maximo de barras de 30min en la posicion
}


def _hour_fraction(index):
    return index.hour + index.minute / 60.0


def indicators(df, hora_entrada, k_entrada, k_salida, n_vol, hold_bars):
    idx = df.index
    hour_frac = _hour_fraction(idx)
    day_key = idx.floor("D")

    # Barra de apertura de la sesion de Londres (una por dia).
    is_london_open_bar = np.isclose(hour_frac, LONDON_OPEN_HOUR, atol=_HOUR_TOL)

    # Precio de referencia de la sesion: precio de apertura de la barra de Londres,
    # propagado hacia adelante SOLO dentro del mismo dia (ffill, nunca bfill).
    ref_price_raw = df["open"].where(is_london_open_bar)
    ref_price = ref_price_raw.groupby(day_key).ffill()

    # Retorno acumulado desde la apertura de Londres hasta el cierre de cada barra.
    ret_session_london = df["close"] / ref_price - 1.0

    # Retornos de 30min y su desviacion tipica movil (usa solo barras ya cerradas
    # hasta la barra actual incluida).
    ret30 = df["close"].pct_change()
    vol30 = ret30.rolling(n_vol, min_periods=n_vol).std()

    # Barra objetivo del solapamiento Londres-NY donde se evalua la entrada.
    is_entry_hour = np.isclose(hour_frac, hora_entrada, atol=_HOUR_TOL)

    out = pd.DataFrame(index=df.index)
    out["hour_frac"] = hour_frac
    out["is_london_open_bar"] = is_london_open_bar.astype(float)
    out["ref_price_london"] = ref_price
    out["ret_session_london"] = ret_session_london
    out["ret30"] = ret30
    out["vol30"] = vol30
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["umbral_entrada"] = -k_entrada * vol30
    out["umbral_salida"] = k_salida * vol30
    return out


def generate_signals(df, hora_entrada, k_entrada, k_salida, n_vol, hold_bars):
    ind = indicators(df, hora_entrada, k_entrada, k_salida, n_vol, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    ret_session = ind["ret_session_london"].to_numpy()
    vol30 = ind["vol30"].to_numpy()
    is_entry_hour = ind["is_entry_hour"].to_numpy().astype(bool)
    day_key = ind.index.floor("D").to_numpy()

    # Marca el ultimo indice de cada dia de trading (cierre forzado de la posicion).
    is_day_end = np.zeros(n, dtype=bool)
    if n > 0:
        is_day_end[-1] = True
        is_day_end[:-1] = day_key[1:] != day_key[:-1]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_vol = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret_since_entry = close[i] / entry_price - 1.0

            cond_take_profit = (not np.isnan(entry_vol)) and (
                ret_since_entry > k_salida * entry_vol
            )
            cond_time_exit = bars_held >= hold_bars
            cond_day_end = is_day_end[i]

            if cond_take_profit or cond_time_exit or cond_day_end:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_vol = np.nan
                continue  # no reevaluar entrada en la misma barra en que se sale

        if not in_position:
            valid = is_entry_hour[i] and not np.isnan(ret_session[i]) and not np.isnan(vol30[i])
            if valid and (ret_session[i] < -k_entrada * vol30[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_vol = vol30[i]

    return entries, exits