import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "m": (4, 16, "int"),
}

_HOURS = {8, 12, 16, 20}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def _nivel_k(df, k):
    # Nivel = minimo de los low de las k jornadas de broker YA CERRADAS,
    # congelado al abrir cada jornada de broker (no recalculado intradia).
    hour = df.index.hour
    day_id = df.index.normalize()
    daily_low = df["low"].groupby(day_id).min()
    # minimo rodante de las k jornadas anteriores (ventana cerrada), por jornada
    rolling_min_closed_days = daily_low.rolling(window=k, min_periods=k).min().shift(1)
    # mapear ese valor congelado a cada barra de su jornada
    nivel = day_id.map(rolling_min_closed_days)
    nivel = pd.Series(nivel, index=df.index)
    return nivel


def indicators(df, k, m):
    nivel_k = _nivel_k(df, k)
    tr = _true_range(df)
    atr50 = tr.rolling(window=50, min_periods=50).mean().shift(1)

    perforacion = (df["low"] < nivel_k) & (df["close"] >= nivel_k)

    out = pd.DataFrame(index=df.index)
    out["nivel_k"] = nivel_k
    out["atr50"] = atr50
    out["perforacion"] = perforacion.astype(float)
    out["dist_to_level_atr"] = (df["close"] - nivel_k) / atr50
    return out


def generate_signals(df, k, m):
    ind = indicators(df, k, m)
    nivel_k = ind["nivel_k"]
    atr50 = ind["atr50"]
    perforacion = ind["perforacion"].astype(bool)

    hour = df.index.hour
    hora_ok = hour.isin(_HOURS)
    hora_ok = pd.Series(hora_ok, index=df.index)

    # Dormancia: ninguna otra barra cumplio perforacion en las m barras anteriores
    perforacion_int = perforacion.astype(int)
    prior_sum = perforacion_int.rolling(window=m, min_periods=1).sum().shift(1).fillna(0)
    primer_barrido = prior_sum == 0

    valid_level = nivel_k.notna() & atr50.notna()

    entry_cond = hora_ok & perforacion & primer_barrido & valid_level

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_bars = max(4, min(12, 3 * k))

    in_position = False
    entry_idx = -1
    entry_nivel = np.nan
    entry_atr = np.nan

    close_arr = df["close"].values
    hour_arr = hour.values
    entry_cond_arr = entry_cond.values
    nivel_arr = nivel_k.values
    atr_arr = atr50.values

    i = 0
    while i < n:
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_nivel = nivel_arr[i]
                entry_atr = atr_arr[i]
        else:
            bars_since = i - entry_idx
            cond_a = (not np.isnan(entry_atr)) and close_arr[i] >= entry_nivel + 1.0 * entry_atr
            cond_b = (not np.isnan(entry_atr)) and close_arr[i] < entry_nivel - 0.8 * entry_atr
            cond_c = bars_since >= hold_bars
            salida_cond = cond_a or cond_b or cond_c
            if salida_cond:
                if hour_arr[i] != 0:
                    exits.iloc[i] = True
                    in_position = False
                else:
                    # buscar la siguiente barra operable para ejecutar la salida
                    j = i + 1
                    while j < n and hour_arr[j] == 0:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                        in_position = False
                        i = j
        i += 1

    entries = entries & ~exits
    return entries, exits