import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (8, 14, "int"),      # inicio del bloque horario (hora local del índice, 0-23)
    "h_fin": (14, 20, "int"),     # fin del bloque horario (hora local del índice, 0-23)
    "K": (2, 10, "int"),          # barras de lookback para momentum y para el stop de salida
    "N": (5, 40, "int"),          # sesiones (días) usadas para la media de volume por hora
    "hold_bars": (1, 10, "int"),  # barras máximas en posición desde la entrada
}


def _hour_volume_avg(s, N):
    # media de volume de la misma hora del día en las últimas N sesiones,
    # excluyendo la propia barra (shift(1) antes del rolling => solo pasado)
    return s.shift(1).rolling(N, min_periods=max(3, N // 3)).mean()


def indicators(df, h_ini, h_fin, K, N, hold_bars):
    hour_of_day = df.index.hour
    day = df.index.normalize()

    # retorno acumulado del día hasta la barra cerrada anterior
    day_open = df.groupby(day)["open"].transform("first")
    close_prev = df["close"].shift(1)
    daily_return_prev = (close_prev - day_open) / day_open

    # momentum de las últimas K barras: close actual vs close K barras atrás
    close_ratio_k = df["close"] / df["close"].shift(K) - 1.0

    # volume relativo a la media histórica de esa misma hora del día
    vol_avg = df.groupby(hour_of_day)["volume"].transform(
        lambda s: _hour_volume_avg(s, N)
    )
    volume_ratio = df["volume"] / vol_avg

    # mínimo de las K barras previas (usado como umbral de salida al entrar)
    min_low_k = df["low"].rolling(K).min().shift(1)

    in_block = ((hour_of_day >= h_ini) & (hour_of_day <= h_fin)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["daily_return_prev"] = daily_return_prev
    out["close_ratio_k"] = close_ratio_k
    out["volume_ratio"] = volume_ratio
    out["min_low_k"] = min_low_k
    out["hour_of_day"] = hour_of_day.astype(float)
    out["in_block"] = in_block
    return out


def generate_signals(df, h_ini, h_fin, K, N, hold_bars):
    ind = indicators(df, h_ini, h_fin, K, N, hold_bars)

    hour_of_day = df.index.hour
    day = df.index.normalize()

    in_block = (hour_of_day >= h_ini) & (hour_of_day <= h_fin)
    cond_a = ind["daily_return_prev"] > 0
    cond_b = ind["close_ratio_k"] > 0
    cond_c = ind["volume_ratio"] > 1.0

    raw_entries = (in_block & cond_a & cond_b & cond_c).fillna(False)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    hours = hour_of_day.to_numpy()
    days = day.to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    threshold = -np.inf

    for i in range(n):
        if in_pos:
            breach = close[i] < threshold
            time_exit = (i - entry_i) >= hold_bars
            session_exit = (hours[i] >= h_fin) or (days[i] != days[entry_i])
            if breach or time_exit or session_exit:
                exits[i] = True
                in_pos = False
        else:
            if raw_entries_arr[i]:
                lo = max(0, i - K)
                window = low[lo:i]
                threshold = window.min() if window.size > 0 else -np.inf
                entries[i] = True
                in_pos = True
                entry_i = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s